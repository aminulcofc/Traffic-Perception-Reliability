from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.io import loadmat


PRIMARY_CLASSES = ("car", "bus")

KNOWN_EXCEPTION_SEQUENCE = "MVI_20064"
KNOWN_EXCEPTION_COLUMN_1BASED = 26
KNOWN_EXCEPTION_FRAMES = frozenset(
    {
        320,
        321,
        322,
        323,
        324,
    }
)


@dataclass(frozen=True)
class FrameClassGroundTruth:
    """Tracking GT for one class in one frame."""

    boxes: np.ndarray
    trajectory_columns_1based: np.ndarray


@dataclass(frozen=True)
class SequenceTrackingGroundTruth:
    """Validated MAT-authoritative tracking GT for one sequence."""

    sequence_name: str
    frame_nums: tuple[int, ...]
    trajectory_class_by_column_1based: dict[int, str]
    xml_target_id_by_column_1based: dict[int, int]
    per_class_by_frame: dict[
        str,
        dict[int, FrameClassGroundTruth],
    ]
    active_mat_observations: int
    exact_mat_xml_matches: int
    known_exception_observations: int
    primary_trajectory_count: int
    primary_observation_count: int


def rounded_xml_association_geometry(
    target: ET.Element,
) -> tuple[float, float, float, float]:
    """Return the validated XML geometry used only for MAT/XML association."""

    box = target.find("box")

    if box is None:
        raise ValueError(
            "XML target has no box element."
        )

    values = [
        float(box.get(name))
        for name in (
            "left",
            "top",
            "width",
            "height",
        )
    ]

    left, top, width, height = [
        max(
            1,
            math.floor(value + 0.5),
        )
        for value in values
    ]

    return (
        left + width / 2.0,
        top + height,
        float(width),
        float(height),
    )


def mat_xywh_to_zero_based_xyxy(
    x_center: float,
    y_bottom: float,
    width: float,
    height: float,
) -> np.ndarray:
    """Convert supplied MAT X/Y/W/H to frozen zero-based continuous XYXY."""

    x1 = (
        float(x_center)
        - float(width) / 2.0
        - 1.0
    )

    y1 = (
        float(y_bottom)
        - float(height)
        - 1.0
    )

    x2 = x1 + float(width)
    y2 = y1 + float(height)

    box = np.asarray(
        [
            x1,
            y1,
            x2,
            y2,
        ],
        dtype=np.float32,
    )

    if not np.all(
        np.isfinite(box)
    ):
        raise ValueError(
            "Non-finite MAT tracking geometry."
        )

    if not (
        box[2] > box[0]
        and box[3] > box[1]
    ):
        raise ValueError(
            f"Non-positive MAT tracking box: {box.tolist()}"
        )

    return box


def _parse_xml_lookup(
    xml_path: Path,
) -> dict[
    int,
    dict[
        tuple[float, float, float, float],
        list[tuple[int, str]],
    ],
]:
    """Build exact rounded-geometry lookup for trajectory class association."""

    root = ET.parse(
        xml_path
    ).getroot()

    lookup = {}

    for frame in root.findall(
        "frame"
    ):
        frame_num = int(
            frame.get("num")
        )

        geometry_map = defaultdict(
            list
        )

        for target in frame.findall(
            "./target_list/target"
        ):
            attribute = target.find(
                "attribute"
            )

            if attribute is None:
                raise ValueError(
                    f"{xml_path.name} frame {frame_num}: "
                    "target has no attribute element."
                )

            vehicle_type = attribute.get(
                "vehicle_type"
            )

            if vehicle_type is None:
                raise ValueError(
                    f"{xml_path.name} frame {frame_num}: "
                    "target has no vehicle_type."
                )

            target_id = int(
                target.get("id")
            )

            geometry = (
                rounded_xml_association_geometry(
                    target
                )
            )

            geometry_map[
                geometry
            ].append(
                (
                    target_id,
                    str(vehicle_type),
                )
            )

        lookup[
            frame_num
        ] = dict(
            geometry_map
        )

    return lookup


def _is_known_exception(
    sequence_name: str,
    frame_num: int,
    column_1based: int,
) -> bool:
    return (
        sequence_name
        == KNOWN_EXCEPTION_SEQUENCE
        and column_1based
        == KNOWN_EXCEPTION_COLUMN_1BASED
        and frame_num
        in KNOWN_EXCEPTION_FRAMES
    )


def load_sequence_tracking_ground_truth(
    xml_path: Path | str,
    mat_path: Path | str,
) -> SequenceTrackingGroundTruth:
    """Load and validate one Train sequence under frozen D045."""

    xml_path = Path(
        xml_path
    )

    mat_path = Path(
        mat_path
    )

    if not xml_path.is_file():
        raise FileNotFoundError(
            xml_path
        )

    if not mat_path.is_file():
        raise FileNotFoundError(
            mat_path
        )

    if xml_path.stem != mat_path.stem:
        raise ValueError(
            "XML/MAT sequence-name mismatch: "
            f"{xml_path.stem} != {mat_path.stem}"
        )

    sequence_name = xml_path.stem

    xml_lookup = _parse_xml_lookup(
        xml_path
    )

    gt = loadmat(
        mat_path,
        struct_as_record=False,
        squeeze_me=False,
    )["gtInfo"][0, 0]

    X = np.asarray(
        gt.X
    )

    Y = np.asarray(
        gt.Y
    )

    W = np.asarray(
        gt.W
    )

    H = np.asarray(
        gt.H
    )

    frame_nums = np.asarray(
        gt.frameNums
    ).ravel().astype(int)

    if not (
        X.shape
        == Y.shape
        == W.shape
        == H.shape
    ):
        raise ValueError(
            "MAT X/Y/W/H shape mismatch."
        )

    if X.shape[0] != len(
        frame_nums
    ):
        raise ValueError(
            "MAT frameNums length does not match trajectory matrices."
        )

    class_sets = defaultdict(
        set
    )

    target_id_sets = defaultdict(
        set
    )

    active_columns = set()

    active_observation_count = 0
    exact_match_count = 0
    known_exception_count = 0

    for row, frame_num in enumerate(
        frame_nums
    ):
        active_cols = np.flatnonzero(
            (W[row] > 0)
            & (H[row] > 0)
        )

        for col0 in active_cols:
            column_1based = (
                int(col0)
                + 1
            )

            active_columns.add(
                column_1based
            )

            active_observation_count += 1

            geometry = (
                float(X[row, col0]),
                float(Y[row, col0]),
                float(W[row, col0]),
                float(H[row, col0]),
            )

            matches = (
                xml_lookup
                .get(
                    int(frame_num),
                    {},
                )
                .get(
                    geometry,
                    [],
                )
            )

            if len(matches) == 0:
                if _is_known_exception(
                    sequence_name,
                    int(frame_num),
                    column_1based,
                ):
                    known_exception_count += 1
                    continue

                raise RuntimeError(
                    "Unexpected unmatched MAT observation: "
                    f"{sequence_name} "
                    f"frame={int(frame_num)} "
                    f"column={column_1based} "
                    f"geometry={geometry}"
                )

            if len(matches) != 1:
                raise RuntimeError(
                    "Ambiguous MAT/XML geometry association: "
                    f"{sequence_name} "
                    f"frame={int(frame_num)} "
                    f"column={column_1based} "
                    f"matches={matches}"
                )

            target_id, vehicle_type = (
                matches[0]
            )

            class_sets[
                column_1based
            ].add(
                vehicle_type
            )

            target_id_sets[
                column_1based
            ].add(
                int(target_id)
            )

            exact_match_count += 1

    trajectory_class = {}
    trajectory_target_id = {}

    for column_1based in sorted(
        active_columns
    ):
        classes = class_sets.get(
            column_1based,
            set(),
        )

        target_ids = (
            target_id_sets.get(
                column_1based,
                set(),
            )
        )

        if len(classes) != 1:
            raise RuntimeError(
                "Trajectory does not have exactly one "
                "stable XML-derived class: "
                f"{sequence_name} "
                f"column={column_1based} "
                f"classes={sorted(classes)}"
            )

        if len(target_ids) != 1:
            raise RuntimeError(
                "Trajectory does not have exactly one "
                "stable XML target ID across matched observations: "
                f"{sequence_name} "
                f"column={column_1based} "
                f"target_ids={sorted(target_ids)}"
            )

        trajectory_class[
            column_1based
        ] = next(
            iter(classes)
        )

        trajectory_target_id[
            column_1based
        ] = next(
            iter(target_ids)
        )

    if (
        sequence_name
        == KNOWN_EXCEPTION_SEQUENCE
    ):
        exception_class = (
            trajectory_class.get(
                KNOWN_EXCEPTION_COLUMN_1BASED
            )
        )

        if exception_class != "car":
            raise RuntimeError(
                "Known MVI_20064 column-26 "
                "stable-class invariant failed."
            )

    per_class_lists = {
        class_name: defaultdict(
            lambda: (
                [],
                [],
            )
        )
        for class_name in PRIMARY_CLASSES
    }

    primary_observation_count = 0

    for row, frame_num in enumerate(
        frame_nums
    ):
        active_cols = np.flatnonzero(
            (W[row] > 0)
            & (H[row] > 0)
        )

        for col0 in active_cols:
            column_1based = (
                int(col0)
                + 1
            )

            vehicle_type = (
                trajectory_class[
                    column_1based
                ]
            )

            if (
                vehicle_type
                not in PRIMARY_CLASSES
            ):
                continue

            box = (
                mat_xywh_to_zero_based_xyxy(
                    X[row, col0],
                    Y[row, col0],
                    W[row, col0],
                    H[row, col0],
                )
            )

            boxes, ids = (
                per_class_lists[
                    vehicle_type
                ][
                    int(frame_num)
                ]
            )

            boxes.append(
                box
            )

            ids.append(
                column_1based
            )

            primary_observation_count += 1

    per_class_by_frame = {}

    for class_name in PRIMARY_CLASSES:
        frame_map = {}

        for frame_num in frame_nums:
            frame_num = int(
                frame_num
            )

            boxes, ids = (
                per_class_lists[
                    class_name
                ].get(
                    frame_num,
                    (
                        [],
                        [],
                    ),
                )
            )

            if boxes:
                box_array = np.stack(
                    boxes,
                    axis=0,
                ).astype(
                    np.float32,
                    copy=False,
                )
            else:
                box_array = np.empty(
                    (
                        0,
                        4,
                    ),
                    dtype=np.float32,
                )

            id_array = np.asarray(
                ids,
                dtype=np.int64,
            )

            frame_map[
                frame_num
            ] = FrameClassGroundTruth(
                boxes=box_array,
                trajectory_columns_1based=id_array,
            )

        per_class_by_frame[
            class_name
        ] = frame_map

    primary_trajectory_count = sum(
        1
        for vehicle_type
        in trajectory_class.values()
        if vehicle_type
        in PRIMARY_CLASSES
    )

    return SequenceTrackingGroundTruth(
        sequence_name=sequence_name,
        frame_nums=tuple(
            int(x)
            for x in frame_nums
        ),
        trajectory_class_by_column_1based=dict(
            trajectory_class
        ),
        xml_target_id_by_column_1based=dict(
            trajectory_target_id
        ),
        per_class_by_frame=per_class_by_frame,
        active_mat_observations=int(
            active_observation_count
        ),
        exact_mat_xml_matches=int(
            exact_match_count
        ),
        known_exception_observations=int(
            known_exception_count
        ),
        primary_trajectory_count=int(
            primary_trajectory_count
        ),
        primary_observation_count=int(
            primary_observation_count
        ),
    )
