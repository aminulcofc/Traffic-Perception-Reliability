"""UA-DETRAC XML annotation parsing for the frozen thesis protocol."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

from .geometry import BoxXYXY, xml_ltwh_to_xyxy


PRIMARY_CLASSES = {"car": 0, "bus": 1}


@dataclass(frozen=True)
class GroundTruth:
    frame_num: int
    target_id: int
    class_name: str
    class_id: int
    box: BoxXYXY


@dataclass(frozen=True)
class InvalidIgnoredRegion:
    index: int
    left: float
    top: float
    width: float
    height: float
    reason: str


@dataclass
class SequenceAnnotations:
    sequence_name: str
    ignored_regions: list[BoxXYXY]
    invalid_ignored_regions: list[InvalidIgnoredRegion]
    xml_present_frames: list[int]
    primary_ground_truth: list[GroundTruth]


def _read_ltwh(box_element: ET.Element) -> tuple[float, float, float, float]:
    return (
        float(box_element.attrib["left"]),
        float(box_element.attrib["top"]),
        float(box_element.attrib["width"]),
        float(box_element.attrib["height"]),
    )


def parse_sequence_xml(path: str | Path) -> SequenceAnnotations:
    """Parse one UA-DETRAC XML sequence under frozen D042 rules."""
    path = Path(path)
    root = ET.parse(path).getroot()

    if root.tag != "sequence":
        raise ValueError(f"Unexpected XML root tag: {root.tag}")

    sequence_name = root.attrib["name"]

    ignored_regions: list[BoxXYXY] = []
    invalid_ignored_regions: list[InvalidIgnoredRegion] = []

    ignored_root = root.find("ignored_region")

    if ignored_root is not None:
        for index, box_element in enumerate(ignored_root.findall("box"), start=1):
            left, top, width, height = _read_ltwh(box_element)

            try:
                converted = xml_ltwh_to_xyxy(left, top, width, height)
            except ValueError as exc:
                invalid_ignored_regions.append(
                    InvalidIgnoredRegion(
                        index=index,
                        left=left,
                        top=top,
                        width=width,
                        height=height,
                        reason=str(exc),
                    )
                )
                continue

            ignored_regions.append(converted)

    xml_present_frames: list[int] = []
    primary_ground_truth: list[GroundTruth] = []

    for frame_element in root.findall("frame"):
        frame_num = int(frame_element.attrib["num"])
        xml_present_frames.append(frame_num)

        target_list = frame_element.find("target_list")

        if target_list is None:
            continue

        for target_element in target_list.findall("target"):
            target_id = int(target_element.attrib["id"])
            box_element = target_element.find("box")
            attribute_element = target_element.find("attribute")

            if box_element is None or attribute_element is None:
                raise ValueError(
                    f"Missing box/attribute in {sequence_name}, "
                    f"frame={frame_num}, target={target_id}"
                )

            vehicle_type = attribute_element.attrib["vehicle_type"]

            if vehicle_type not in PRIMARY_CLASSES:
                continue

            left, top, width, height = _read_ltwh(box_element)
            box = xml_ltwh_to_xyxy(left, top, width, height)

            primary_ground_truth.append(
                GroundTruth(
                    frame_num=frame_num,
                    target_id=target_id,
                    class_name=vehicle_type,
                    class_id=PRIMARY_CLASSES[vehicle_type],
                    box=box,
                )
            )

    if len(xml_present_frames) != len(set(xml_present_frames)):
        raise ValueError(f"Duplicate XML frame numbers in {sequence_name}")

    return SequenceAnnotations(
        sequence_name=sequence_name,
        ignored_regions=ignored_regions,
        invalid_ignored_regions=invalid_ignored_regions,
        xml_present_frames=xml_present_frames,
        primary_ground_truth=primary_ground_truth,
    )
