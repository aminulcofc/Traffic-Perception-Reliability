from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from ultralytics import YOLO

import scripts.run_exp034.run_exp034_d043 as exp034
import scripts.run_exp034.d043_policy as d043_policy

import src.ua_detrac.annotations as annotation_module
import src.ua_detrac.inference as inference_module
import src.ua_detrac.taxonomy as taxonomy_module

from src.ua_detrac.annotations import (
    parse_sequence_xml,
)

from src.ua_detrac.inference import (
    predict_primary_frame,
    verify_inference_provenance,
)

from scripts.run_exp034.d043_policy import (
    filter_degenerate_postclip_predictions,
)

from scripts.run_exp035.tracking_gt import (
    load_sequence_tracking_ground_truth,
)

from scripts.run_exp035.tracking_adapter import (
    PerClassByteTrack,
    verify_bytetrack_provenance,
)

from scripts.run_exp035.tracking_metrics import (
    ClassSequenceMetrics,
    combine_classes_detection_averaged,
    combine_sequence_metric_results,
    evaluate_class_sequence,
    verify_tracking_metric_provenance,
)


EXPERIMENT_ID = (
    "EXP-035_YOLO11s_UADETRAC_Train_"
    "SourceOnly_ByteTrack"
)

PROJECT_ROOT = Path(
    r"C:\Users\aminu\traffic-ctta-thesis"
)

DATA_ROOT = Path(
    r"C:\Users\aminu\traffic-ctta-data"
    r"\UA-DETRAC\working"
)

IMAGE_ROOT = (
    DATA_ROOT
    / "DETRAC-Images"
)

ANNOTATION_ROOT = (
    DATA_ROOT
    / "DETRAC-Annos"
)

XML_ROOT = (
    ANNOTATION_ROOT
    / "Train-XML"
    / "DETRAC-Train-Annotations-XML"
)

MAT_ROOT = (
    ANNOTATION_ROOT
    / "Train-MAT"
    / "DETRAC-Train-Annotations-MAT"
)

CHECKPOINT = (
    PROJECT_ROOT
    / "experiments"
    / "EXP-001_YOLO11s_D0_ClearDay_Train"
    / "weights"
    / "best.pt"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "experiments"
    / "milestone_3A_ctta"
    / "development"
    / EXPERIMENT_ID
)

SEQUENCE_ROOT = (
    OUTPUT_ROOT
    / "sequence_results"
)

METADATA_PATH = (
    OUTPUT_ROOT
    / "run_metadata.json"
)

FINAL_METRICS_PATH = (
    OUTPUT_ROOT
    / "final_metrics.json"
)

SEQUENCE_CSV_PATH = (
    OUTPUT_ROOT
    / "sequence_summary.csv"
)


D045_PATH = (
    PROJECT_ROOT
    / "docs"
    / "project_management"
    / "UA-DETRAC-D045.json"
)


PRIMARY_CLASS_IDS = (
    0,
    1,
)

PRIMARY_CLASS_NAMES = {
    0: "car",
    1: "bus",
}

CLASS_NAME_TO_ID = {
    value: key
    for key, value
    in PRIMARY_CLASS_NAMES.items()
}


EXPECTED_D045_SHA256 = (
    "80DA21835ED5641D9470B4047F603C49"
    "6432F152576CD8A11B6561577554CD76"
)

EXPECTED_CHECKPOINT_SHA256 = (
    "D870EB51EFB7815FE73F4169924134CC"
    "E5AF12BD5714F605AF519C01DD28BA4A"
)

EXPECTED_EXP034_RUNNER_SHA256 = (
    "9E34AF5CB65A154A7A47DA304BF30D3A"
    "49940FDD2B0C9255318F00D24B493292"
)

EXPECTED_ANNOTATION_SHA256 = (
    "34736F226F3187B5B8B8045A51BA87A"
    "FECEFFCD75E71476A1CAF234AB3B8351E"
)

EXPECTED_INFERENCE_SHA256 = (
    "9235899025EBABE2BCAC326D67FE4FFD"
    "3638B3295257CE0902930BD5C432BBBD"
)

EXPECTED_TAXONOMY_SHA256 = (
    "F0642659A3970B547716214E2642A881"
    "58356141E7F9C3A14C8B39DE4C6984EC"
)

EXPECTED_D043_POLICY_SHA256 = (
    "1619B107F2971CCDF6C86C20B7E75B18"
    "AE874E4295060EDCFA79CBB7D010DD1F"
)

EXPECTED_TRACKING_GT_SHA256 = (
    "5F276BB4F69445D367B45CA4241F9AD2"
    "FD43C16ABC57C44C6E2541D082FA46A3"
)

EXPECTED_TRACKING_ADAPTER_SHA256 = (
    "A42392F2B5F9217DE61C221AA5AF760B"
    "9373A63103F2D156195C72E83976F3DB"
)

EXPECTED_TRACKING_METRICS_SHA256 = (
    "9D925FAFB071E3B88295317515BE81442"
    "89EE72957194F01241DC9DAF50704A3"
)


EXPECTED_TRAIN_SEQUENCE_COUNT = 60

EXPECTED_TRAIN_IMAGE_FRAMES = 83791

EXPECTED_XML_PRESENT_FRAMES = 82085

EXPECTED_XML_OMITTED_FRAMES = 1706

EXPECTED_ACTIVE_MAT_OBSERVATIONS = 578234

EXPECTED_EXACT_MAT_XML_MATCHES = 578229

EXPECTED_KNOWN_EXCEPTION_OBSERVATIONS = 5

EXPECTED_PRIMARY_TRAJECTORIES = 5283

EXPECTED_PRIMARY_MAT_OBSERVATIONS = 520012


EXPECTED_EXP034_RAW_PRIMARY_PREDS = 16117291

EXPECTED_EXP034_DEGENERATE_PREDS = 17756

EXPECTED_EXP034_POSITIVE_AREA_PREDS = 16099535


EXPECTED_IMAGE_HEIGHT = 540

EXPECTED_IMAGE_WIDTH = 960

EXPECTED_ORIG_SHAPE = (
    EXPECTED_IMAGE_HEIGHT,
    EXPECTED_IMAGE_WIDTH,
)


def sha256_file(
    path: Path,
) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def jsonable(
    value,
):
    if isinstance(
        value,
        np.ndarray,
    ):
        return value.tolist()

    if isinstance(
        value,
        np.generic,
    ):
        return value.item()

    if isinstance(
        value,
        Path,
    ):
        return str(
            value
        )

    if isinstance(
        value,
        dict,
    ):
        return {
            str(key):
                jsonable(item)

            for key, item
            in value.items()
        }

    if isinstance(
        value,
        (
            list,
            tuple,
        ),
    ):
        return [
            jsonable(item)
            for item in value
        ]

    return value


def json_dump(
    path: Path,
    value,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    temp.write_text(
        json.dumps(
            jsonable(value),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    temp.replace(
        path
    )


def frame_number(
    path: Path,
) -> int:
    return exp034.frame_number(
        path
    )


def ordered_images(
    sequence_dir: Path,
) -> list[Path]:
    return exp034.ordered_images(
        sequence_dir
    )


def synchronize_cuda() -> None:
    exp034.synchronize_cuda()


def hardware_metadata() -> dict:
    return {
        "python":
            sys.version,

        "platform":
            platform.platform(),

        "torch_version":
            torch.__version__,

        "cuda_available":
            torch.cuda.is_available(),

        "torch_cuda_version":
            torch.version.cuda,

        "gpu_name":
            (
                torch.cuda.get_device_name(
                    0
                )
                if torch.cuda.is_available()
                else None
            ),
    }


def dependency_paths() -> dict[str, Path]:
    import scripts.run_exp035.tracking_gt as tracking_gt
    import scripts.run_exp035.tracking_adapter as tracking_adapter
    import scripts.run_exp035.tracking_metrics as tracking_metrics

    return {
        "exp034_runner":
            Path(
                inspect.getfile(
                    exp034
                )
            ),

        "annotations":
            Path(
                inspect.getfile(
                    annotation_module
                )
            ),

        "inference":
            Path(
                inspect.getfile(
                    inference_module
                )
            ),

        "taxonomy":
            Path(
                inspect.getfile(
                    taxonomy_module
                )
            ),

        "d043_policy":
            Path(
                inspect.getfile(
                    d043_policy
                )
            ),

        "tracking_gt":
            Path(
                inspect.getfile(
                    tracking_gt
                )
            ),

        "tracking_adapter":
            Path(
                inspect.getfile(
                    tracking_adapter
                )
            ),

        "tracking_metrics":
            Path(
                inspect.getfile(
                    tracking_metrics
                )
            ),
    }


def verify_dependency_hashes() -> dict[str, str]:
    paths = dependency_paths()

    observed = {
        name:
            sha256_file(
                path
            )

        for name, path
        in paths.items()
    }

    expected = {
        "exp034_runner":
            EXPECTED_EXP034_RUNNER_SHA256,

        "annotations":
            EXPECTED_ANNOTATION_SHA256,

        "inference":
            EXPECTED_INFERENCE_SHA256,

        "taxonomy":
            EXPECTED_TAXONOMY_SHA256,

        "d043_policy":
            EXPECTED_D043_POLICY_SHA256,

        "tracking_gt":
            EXPECTED_TRACKING_GT_SHA256,

        "tracking_adapter":
            EXPECTED_TRACKING_ADAPTER_SHA256,

        "tracking_metrics":
            EXPECTED_TRACKING_METRICS_SHA256,
    }

    if observed != expected:
        raise RuntimeError(
            "EXP-035 dependency hash mismatch: "
            f"expected={expected}, observed={observed}"
        )

    return observed


def verify_d045() -> dict:
    if not D045_PATH.is_file():
        raise FileNotFoundError(
            D045_PATH
        )

    digest = sha256_file(
        D045_PATH
    )

    if (
        digest
        != EXPECTED_D045_SHA256
    ):
        raise RuntimeError(
            "D045 SHA256 mismatch: "
            f"expected {EXPECTED_D045_SHA256}, "
            f"got {digest}"
        )

    record = json.loads(
        D045_PATH.read_text(
            encoding="utf-8"
        )
    )

    if (
        record.get("status")
        != "FROZEN_BEFORE_EXECUTION"
    ):
        raise RuntimeError(
            "Unexpected D045 status."
        )

    if (
        record[
            "experiment"
        ][
            "experiment_id"
        ]
        != EXPERIMENT_ID
    ):
        raise RuntimeError(
            "D045 experiment ID mismatch."
        )

    if (
        record[
            "experiment"
        ][
            "held_out_test_accessed"
        ]
        is not False
    ):
        raise RuntimeError(
            "D045 held-out Test invariant failed."
        )

    return record


def audit_train_layout() -> tuple[
    list[Path],
    dict,
]:
    xml_files, exp034_layout = (
        exp034.audit_train_layout()
    )

    if not MAT_ROOT.is_dir():
        raise FileNotFoundError(
            MAT_ROOT
        )

    mat_files = sorted(
        MAT_ROOT.glob(
            "*.mat"
        )
    )

    if (
        len(mat_files)
        != EXPECTED_TRAIN_SEQUENCE_COUNT
    ):
        raise RuntimeError(
            "Unexpected Train MAT sequence count: "
            f"{len(mat_files)}"
        )

    xml_names = {
        path.stem
        for path in xml_files
    }

    mat_names = {
        path.stem
        for path in mat_files
    }

    if xml_names != mat_names:
        raise RuntimeError(
            "Train XML/MAT sequence-name mismatch."
        )

    if (
        exp034_layout[
            "sequence_count"
        ]
        != EXPECTED_TRAIN_SEQUENCE_COUNT
    ):
        raise RuntimeError(
            "Train sequence-count mismatch."
        )

    if (
        exp034_layout[
            "total_image_frames"
        ]
        != EXPECTED_TRAIN_IMAGE_FRAMES
    ):
        raise RuntimeError(
            "Train image-frame count mismatch."
        )

    if (
        exp034_layout[
            "xml_present_frames"
        ]
        != EXPECTED_XML_PRESENT_FRAMES
    ):
        raise RuntimeError(
            "Train XML-present count mismatch."
        )

    if (
        exp034_layout[
            "xml_omitted_frames"
        ]
        != EXPECTED_XML_OMITTED_FRAMES
    ):
        raise RuntimeError(
            "Train XML-omitted count mismatch."
        )

    mat_map = {
        path.stem:
            path
        for path in mat_files
    }

    totals = {
        "active_mat_observations":
            0,

        "exact_mat_xml_matches":
            0,

        "known_exception_observations":
            0,

        "primary_trajectories":
            0,

        "primary_mat_observations":
            0,
    }

    per_sequence = []

    for xml_path in xml_files:
        sequence_name = (
            xml_path.stem
        )

        tracking_gt = (
            load_sequence_tracking_ground_truth(
                xml_path,
                mat_map[
                    sequence_name
                ],
            )
        )

        totals[
            "active_mat_observations"
        ] += (
            tracking_gt
            .active_mat_observations
        )

        totals[
            "exact_mat_xml_matches"
        ] += (
            tracking_gt
            .exact_mat_xml_matches
        )

        totals[
            "known_exception_observations"
        ] += (
            tracking_gt
            .known_exception_observations
        )

        totals[
            "primary_trajectories"
        ] += (
            tracking_gt
            .primary_trajectory_count
        )

        totals[
            "primary_mat_observations"
        ] += (
            tracking_gt
            .primary_observation_count
        )

        per_sequence.append({
            "sequence_name":
                sequence_name,

            "mat_frames":
                len(
                    tracking_gt.frame_nums
                ),

            "active_mat_observations":
                tracking_gt
                .active_mat_observations,

            "primary_trajectories":
                tracking_gt
                .primary_trajectory_count,

            "primary_mat_observations":
                tracking_gt
                .primary_observation_count,
        })

    expected_totals = {
        "active_mat_observations":
            EXPECTED_ACTIVE_MAT_OBSERVATIONS,

        "exact_mat_xml_matches":
            EXPECTED_EXACT_MAT_XML_MATCHES,

        "known_exception_observations":
            EXPECTED_KNOWN_EXCEPTION_OBSERVATIONS,

        "primary_trajectories":
            EXPECTED_PRIMARY_TRAJECTORIES,

        "primary_mat_observations":
            EXPECTED_PRIMARY_MAT_OBSERVATIONS,
    }

    if totals != expected_totals:
        raise RuntimeError(
            "Train MAT tracking-GT invariant mismatch: "
            f"expected={expected_totals}, "
            f"observed={totals}"
        )

    return (
        xml_files,
        {
            "exp034_layout":
                exp034_layout,

            "mat_totals":
                totals,

            "mat_sequences":
                per_sequence,
        },
    )


def preflight() -> tuple[
    list[Path],
    dict,
]:
    print(
        "EXPERIMENT_ID=",
        EXPERIMENT_ID,
    )

    print(
        "MODE=PREFLIGHT"
    )

    print(
        "HELD_OUT_TEST_ACCESSED=False"
    )

    d045 = verify_d045()

    print(
        "D045_SHA256=",
        EXPECTED_D045_SHA256,
    )

    dependency_hashes = (
        verify_dependency_hashes()
    )

    print(
        "DEPENDENCY_HASHES=PASS"
    )

    checkpoint_provenance = (
        verify_inference_provenance(
            CHECKPOINT
        )
    )

    if (
        checkpoint_provenance[
            "checkpoint_sha256"
        ]
        != EXPECTED_CHECKPOINT_SHA256
    ):
        raise RuntimeError(
            "Unexpected checkpoint provenance."
        )

    print(
        "CHECKPOINT_SHA256=",
        checkpoint_provenance[
            "checkpoint_sha256"
        ],
    )

    tracker_provenance = (
        verify_bytetrack_provenance()
    )

    print(
        "BYTETRACK_SOURCE_SHA256=",
        tracker_provenance[
            "bytetrack_source_sha256"
        ],
    )

    print(
        "BYTETRACK_CONFIG_SHA256=",
        tracker_provenance[
            "bytetrack_config_sha256"
        ],
    )

    metric_provenance = (
        verify_tracking_metric_provenance()
    )

    print(
        "TRACKEVAL_VERSION=",
        metric_provenance[
            "trackeval_version"
        ],
    )

    xml_files, layout = (
        audit_train_layout()
    )

    print(
        "TRAIN_SEQUENCES=",
        len(
            xml_files
        ),
    )

    print(
        "CHRONOLOGICAL_IMAGE_FRAMES=",
        layout[
            "exp034_layout"
        ][
            "total_image_frames"
        ],
    )

    print(
        "XML_PRESENT_FRAMES=",
        layout[
            "exp034_layout"
        ][
            "xml_present_frames"
        ],
    )

    print(
        "XML_OMITTED_FRAMES=",
        layout[
            "exp034_layout"
        ][
            "xml_omitted_frames"
        ],
    )

    print(
        "ACTIVE_MAT_OBSERVATIONS=",
        layout[
            "mat_totals"
        ][
            "active_mat_observations"
        ],
    )

    print(
        "PRIMARY_TRAJECTORIES=",
        layout[
            "mat_totals"
        ][
            "primary_trajectories"
        ],
    )

    print(
        "PRIMARY_MAT_OBSERVATIONS=",
        layout[
            "mat_totals"
        ][
            "primary_mat_observations"
        ],
    )

    print(
        "OUTPUT_ROOT=",
        OUTPUT_ROOT,
    )

    print(
        "OUTPUT_ROOT_EXISTS=",
        OUTPUT_ROOT.exists(),
    )

    if OUTPUT_ROOT.exists():
        raise RuntimeError(
            "EXP-035 output directory already exists "
            "before first execution. Refusing ambiguous start."
        )

    print(
        "FROZEN_EXP034_FILES_MODIFIED=False"
    )

    print(
        "DATASET_FILES_MODIFIED=False"
    )

    print(
        "HELD_OUT_TEST_ACCESSED=False"
    )

    print(
        "EXP035_PREFLIGHT=PASS"
    )

    return (
        xml_files,
        {
            "d045":
                d045,

            "dependency_hashes":
                dependency_hashes,

            "checkpoint_provenance":
                checkpoint_provenance,

            "tracker_provenance":
                tracker_provenance,

            "metric_provenance":
                metric_provenance,

            "layout":
                layout,
        },
    )


def empty_payload() -> dict:
    payload = {}

    for class_name in (
        "car",
        "bus",
    ):
        payload[
            f"{class_name}_frame_nums"
        ] = np.empty(
            (0,),
            dtype=np.int32,
        )

        payload[
            f"{class_name}_boxes"
        ] = np.empty(
            (0, 4),
            dtype=np.float32,
        )

        payload[
            f"{class_name}_track_ids"
        ] = np.empty(
            (0,),
            dtype=np.int64,
        )

        payload[
            f"{class_name}_confidences"
        ] = np.empty(
            (0,),
            dtype=np.float32,
        )

    return payload


def finalize_payload(
    lists: dict,
) -> dict:
    payload = {}

    for class_name in (
        "car",
        "bus",
    ):
        frames = lists[
            class_name
        ][
            "frame_nums"
        ]

        boxes = lists[
            class_name
        ][
            "boxes"
        ]

        track_ids = lists[
            class_name
        ][
            "track_ids"
        ]

        confidences = lists[
            class_name
        ][
            "confidences"
        ]

        if frames:
            payload[
                f"{class_name}_frame_nums"
            ] = np.concatenate(
                frames
            ).astype(
                np.int32,
                copy=False,
            )

            payload[
                f"{class_name}_boxes"
            ] = np.concatenate(
                boxes,
                axis=0,
            ).astype(
                np.float32,
                copy=False,
            )

            payload[
                f"{class_name}_track_ids"
            ] = np.concatenate(
                track_ids
            ).astype(
                np.int64,
                copy=False,
            )

            payload[
                f"{class_name}_confidences"
            ] = np.concatenate(
                confidences
            ).astype(
                np.float32,
                copy=False,
            )
        else:
            empty = empty_payload()

            for suffix in (
                "frame_nums",
                "boxes",
                "track_ids",
                "confidences",
            ):
                payload[
                    f"{class_name}_{suffix}"
                ] = empty[
                    f"{class_name}_{suffix}"
                ]

    return payload


def payload_frame_maps(
    payload: dict,
    class_name: str,
) -> tuple[
    dict[int, np.ndarray],
    dict[int, np.ndarray],
]:
    frames = np.asarray(
        payload[
            f"{class_name}_frame_nums"
        ],
        dtype=np.int32,
    )

    boxes = np.asarray(
        payload[
            f"{class_name}_boxes"
        ],
        dtype=np.float32,
    ).reshape(
        -1,
        4,
    )

    track_ids = np.asarray(
        payload[
            f"{class_name}_track_ids"
        ],
        dtype=np.int64,
    ).reshape(
        -1
    )

    if not (
        len(frames)
        == len(boxes)
        == len(track_ids)
    ):
        raise RuntimeError(
            f"{class_name}: saved tracker payload "
            "length mismatch."
        )

    box_map = {}
    id_map = {}

    if len(frames) == 0:
        return (
            box_map,
            id_map,
        )

    unique_frames, starts = (
        np.unique(
            frames,
            return_index=True,
        )
    )

    order = np.argsort(
        starts
    )

    unique_frames = (
        unique_frames[
            order
        ]
    )

    starts = starts[
        order
    ]

    ends = np.concatenate(
        [
            starts[1:],
            np.asarray(
                [
                    len(frames)
                ],
                dtype=starts.dtype,
            ),
        ]
    )

    for frame_num, start, end in zip(
        unique_frames,
        starts,
        ends,
    ):
        frame_num = int(
            frame_num
        )

        box_map[
            frame_num
        ] = boxes[
            start:end
        ]

        id_map[
            frame_num
        ] = track_ids[
            start:end
        ]

    return (
        box_map,
        id_map,
    )


def sequence_artifact_paths(
    sequence_name: str,
) -> tuple[
    Path,
    Path,
]:
    return (
        SEQUENCE_ROOT
        / f"{sequence_name}.npz",

        SEQUENCE_ROOT
        / f"{sequence_name}.json",
    )


def save_sequence_artifact(
    sequence_name: str,
    payload: dict,
    summary: dict,
) -> None:
    SEQUENCE_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    npz_path, json_path = (
        sequence_artifact_paths(
            sequence_name
        )
    )

    if (
        npz_path.exists()
        or json_path.exists()
    ):
        raise RuntimeError(
            "Refusing to overwrite sequence artifact: "
            f"{sequence_name}"
        )

    temp_npz = npz_path.with_suffix(
        ".npz.tmp"
    )

    with temp_npz.open(
        "wb"
    ) as handle:
        np.savez_compressed(
            handle,
            **payload,
        )

    temp_npz.replace(
        npz_path
    )

    json_dump(
        json_path,
        summary,
    )


def load_sequence_artifact(
    sequence_name: str,
) -> tuple[
    dict,
    dict,
]:
    npz_path, json_path = (
        sequence_artifact_paths(
            sequence_name
        )
    )

    if not (
        npz_path.is_file()
        and json_path.is_file()
    ):
        raise RuntimeError(
            "Incomplete sequence artifact pair: "
            f"{sequence_name}"
        )

    summary = json.loads(
        json_path.read_text(
            encoding="utf-8"
        )
    )

    if (
        summary.get(
            "experiment_id"
        )
        != EXPERIMENT_ID
    ):
        raise RuntimeError(
            "Resume experiment-ID mismatch: "
            f"{sequence_name}"
        )

    if (
        summary.get(
            "d045_sha256"
        )
        != EXPECTED_D045_SHA256
    ):
        raise RuntimeError(
            "Resume D045 mismatch: "
            f"{sequence_name}"
        )

    with np.load(
        npz_path,
        allow_pickle=False,
    ) as loaded:
        payload = {
            key:
                loaded[
                    key
                ].copy()

            for key
            in loaded.files
        }

    return (
        payload,
        summary,
    )


def build_gt_metric_maps(
    tracking_gt,
    class_name: str,
) -> tuple[
    dict[int, np.ndarray],
    dict[int, np.ndarray],
]:
    boxes = {}
    ids = {}

    for frame_num, frame_gt in (
        tracking_gt
        .per_class_by_frame[
            class_name
        ]
        .items()
    ):
        boxes[
            int(frame_num)
        ] = frame_gt.boxes

        ids[
            int(frame_num)
        ] = (
            frame_gt
            .trajectory_columns_1based
        )

    return (
        boxes,
        ids,
    )


def evaluate_saved_sequence(
    xml_path: Path,
    payload: dict,
) -> dict[str, ClassSequenceMetrics]:
    sequence_name = (
        xml_path.stem
    )

    mat_path = (
        MAT_ROOT
        / f"{sequence_name}.mat"
    )

    annotations = (
        parse_sequence_xml(
            xml_path
        )
    )

    tracking_gt = (
        load_sequence_tracking_ground_truth(
            xml_path,
            mat_path,
        )
    )

    metric_frames = tuple(
        int(x)
        for x
        in annotations
        .xml_present_frames
    )

    output = {}

    for class_name in (
        "car",
        "bus",
    ):
        (
            gt_boxes_by_frame,
            gt_ids_by_frame,
        ) = build_gt_metric_maps(
            tracking_gt,
            class_name,
        )

        (
            tracker_boxes_by_frame,
            tracker_ids_by_frame,
        ) = payload_frame_maps(
            payload,
            class_name,
        )

        output[
            class_name
        ] = evaluate_class_sequence(
            frame_nums=
                metric_frames,

            gt_boxes_by_frame=
                gt_boxes_by_frame,

            gt_ids_by_frame=
                gt_ids_by_frame,

            tracker_boxes_by_frame=
                tracker_boxes_by_frame,

            tracker_ids_by_frame=
                tracker_ids_by_frame,

            ignored_regions=
                annotations
                .ignored_regions,
        )

    return output


def metric_headline(
    result: ClassSequenceMetrics,
) -> dict:
    return {
        "num_timesteps":
            result.num_timesteps,

        "num_gt_dets":
            result.num_gt_dets,

        "tracker_dets_before_ignore":
            result
            .num_tracker_dets_before_ignore,

        "tracker_dets_after_ignore":
            result
            .num_tracker_dets_after_ignore,

        "ignored_region_suppressed":
            result
            .ignored_region_suppressed,

        "num_gt_ids":
            result.num_gt_ids,

        "num_tracker_ids":
            result.num_tracker_ids,

        "HOTA_mean":
            float(
                np.mean(
                    result.hota[
                        "HOTA"
                    ]
                )
            ),

        "DetA_mean":
            float(
                np.mean(
                    result.hota[
                        "DetA"
                    ]
                )
            ),

        "AssA_mean":
            float(
                np.mean(
                    result.hota[
                        "AssA"
                    ]
                )
            ),

        "MOTA":
            float(
                result.clear[
                    "MOTA"
                ]
            ),

        "MOTP":
            float(
                result.clear[
                    "MOTP"
                ]
            ),

        "IDSW":
            int(
                result.clear[
                    "IDSW"
                ]
            ),

        "IDF1":
            float(
                result.identity[
                    "IDF1"
                ]
            ),
    }


def run_sequence(
    xml_path: Path,
) -> tuple[
    dict,
    dict,
    dict[str, ClassSequenceMetrics],
]:
    sequence_name = (
        xml_path.stem
    )

    mat_path = (
        MAT_ROOT
        / f"{sequence_name}.mat"
    )

    sequence_dir = (
        IMAGE_ROOT
        / sequence_name
    )

    images = ordered_images(
        sequence_dir
    )

    annotations = (
        parse_sequence_xml(
            xml_path
        )
    )

    tracking_gt = (
        load_sequence_tracking_ground_truth(
            xml_path,
            mat_path,
        )
    )

    if (
        len(
            tracking_gt.frame_nums
        )
        != len(images)
    ):
        raise RuntimeError(
            f"{sequence_name}: MAT/image chronology mismatch."
        )

    expected_frame_nums = tuple(
        frame_number(
            path
        )
        for path in images
    )

    if (
        tracking_gt.frame_nums
        != expected_frame_nums
    ):
        raise RuntimeError(
            f"{sequence_name}: MAT frameNums/image frame mismatch."
        )

    eligible_frames = set(
        int(x)
        for x
        in annotations.xml_present_frames
    )

    print()
    print(
        "SEQUENCE=",
        sequence_name,
    )

    print(
        "IMAGE_FRAMES=",
        len(images),
    )

    print(
        "XML_PRESENT_FRAMES=",
        len(
            eligible_frames
        ),
    )

    print(
        "MODEL_RESET=loading frozen EXP-001 checkpoint"
    )

    model = YOLO(
        str(
            CHECKPOINT
        )
    )

    tracker = PerClassByteTrack(
        class_ids=
            PRIMARY_CLASS_IDS
    )

    lists = {
        class_name: {
            "frame_nums":
                [],

            "boxes":
                [],

            "track_ids":
                [],

            "confidences":
                [],
        }

        for class_name
        in (
            "car",
            "bus",
        )
    }

    counts = {
        "source_predictions":
            0,

        "raw_primary_predictions":
            0,

        "degenerate_predictions":
            0,

        "positive_area_predictions":
            0,

        "tracker_input":
            {
                "car": 0,
                "bus": 0,
            },

        "tracker_high":
            {
                "car": 0,
                "bus": 0,
            },

        "tracker_low":
            {
                "car": 0,
                "bus": 0,
            },

        "tracker_below_or_equal_low":
            {
                "car": 0,
                "bus": 0,
            },

        "tracker_outputs":
            {
                "car": 0,
                "bus": 0,
            },
    }

    synchronize_cuda()

    start = time.perf_counter()

    for index, image_path in enumerate(
        images,
        start=1,
    ):
        frame_num = frame_number(
            image_path
        )

        prediction = (
            predict_primary_frame(
                model,
                image_path,
            )
        )

        counts[
            "source_predictions"
        ] += int(
            prediction[
                "source_prediction_count"
            ]
        )

        filtered = (
            filter_degenerate_postclip_predictions(
                prediction[
                    "boxes"
                ],
                prediction[
                    "confidences"
                ],
                prediction[
                    "classes"
                ],
            )
        )

        counts[
            "raw_primary_predictions"
        ] += (
            filtered
            .raw_primary_prediction_count
        )

        counts[
            "degenerate_predictions"
        ] += (
            filtered
            .degenerate_postclip_count
        )

        counts[
            "positive_area_predictions"
        ] += (
            filtered
            .positive_area_prediction_count
        )

        frame_tracking = (
            tracker.update(
                filtered.boxes,
                filtered.confidences,
                filtered.classes,
                orig_shape=
                    EXPECTED_ORIG_SHAPE,
            )
        )

        for class_id in (
            PRIMARY_CLASS_IDS
        ):
            class_name = (
                PRIMARY_CLASS_NAMES[
                    class_id
                ]
            )

            class_result = (
                frame_tracking
                .per_class[
                    class_id
                ]
            )

            counts[
                "tracker_input"
            ][
                class_name
            ] += (
                class_result
                .input_detection_count
            )

            counts[
                "tracker_high"
            ][
                class_name
            ] += (
                class_result
                .high_confidence_count
            )

            counts[
                "tracker_low"
            ][
                class_name
            ] += (
                class_result
                .low_confidence_count
            )

            counts[
                "tracker_below_or_equal_low"
            ][
                class_name
            ] += (
                class_result
                .below_or_equal_low_count
            )

            n_output = len(
                class_result
                .output_track_ids
            )

            counts[
                "tracker_outputs"
            ][
                class_name
            ] += int(
                n_output
            )

            if n_output:
                lists[
                    class_name
                ][
                    "frame_nums"
                ].append(
                    np.full(
                        (
                            n_output,
                        ),
                        frame_num,
                        dtype=np.int32,
                    )
                )

                lists[
                    class_name
                ][
                    "boxes"
                ].append(
                    class_result
                    .output_boxes
                )

                lists[
                    class_name
                ][
                    "track_ids"
                ].append(
                    class_result
                    .output_track_ids
                )

                lists[
                    class_name
                ][
                    "confidences"
                ].append(
                    class_result
                    .output_confidences
                )

        if (
            index == 1
            or index % 100 == 0
            or index == len(images)
        ):
            print(
                f"{sequence_name}: "
                f"{index}/{len(images)} chronological frames"
            )

    synchronize_cuda()

    elapsed = (
        time.perf_counter()
        - start
    )

    payload = finalize_payload(
        lists
    )

    metrics = (
        evaluate_saved_sequence(
            xml_path,
            payload,
        )
    )

    summary = {
        "experiment_id":
            EXPERIMENT_ID,

        "sequence_name":
            sequence_name,

        "d045_sha256":
            EXPECTED_D045_SHA256,

        "checkpoint_sha256":
            EXPECTED_CHECKPOINT_SHA256,

        "chronological_image_frames":
            len(images),

        "xml_present_frames":
            len(
                eligible_frames
            ),

        "xml_omitted_frames":
            (
                len(images)
                - len(
                    eligible_frames
                )
            ),

        "active_mat_observations":
            tracking_gt
            .active_mat_observations,

        "primary_trajectories":
            tracking_gt
            .primary_trajectory_count,

        "primary_mat_observations":
            tracking_gt
            .primary_observation_count,

        "counts":
            counts,

        "pipeline_wall_seconds":
            float(
                elapsed
            ),

        "pipeline_fps":
            (
                float(
                    len(images)
                    / elapsed
                )
                if elapsed > 0
                else None
            ),

        "metrics": {
            class_name:
                metric_headline(
                    metrics[
                        class_name
                    ]
                )

            for class_name
            in (
                "car",
                "bus",
            )
        },
    }

    return (
        payload,
        summary,
        metrics,
    )


def aggregate_metric_headline(
    aggregate: dict,
) -> dict:
    hota = aggregate[
        "HOTA"
    ]

    clear = aggregate[
        "CLEAR"
    ]

    identity = aggregate[
        "Identity"
    ]

    return {
        "HOTA_mean":
            float(
                np.mean(
                    hota[
                        "HOTA"
                    ]
                )
            ),

        "DetA_mean":
            float(
                np.mean(
                    hota[
                        "DetA"
                    ]
                )
            ),

        "AssA_mean":
            float(
                np.mean(
                    hota[
                        "AssA"
                    ]
                )
            ),

        "HOTA_threshold_values":
            hota[
                "HOTA"
            ],

        "DetA_threshold_values":
            hota[
                "DetA"
            ],

        "AssA_threshold_values":
            hota[
                "AssA"
            ],

        "MOTA":
            float(
                clear[
                    "MOTA"
                ]
            ),

        "MOTP":
            float(
                clear[
                    "MOTP"
                ]
            ),

        "IDSW":
            int(
                clear[
                    "IDSW"
                ]
            ),

        "Frag":
            int(
                clear[
                    "Frag"
                ]
            ),

        "MT":
            int(
                clear[
                    "MT"
                ]
            ),

        "PT":
            int(
                clear[
                    "PT"
                ]
            ),

        "ML":
            int(
                clear[
                    "ML"
                ]
            ),

        "IDF1":
            float(
                identity[
                    "IDF1"
                ]
            ),

        "IDP":
            float(
                identity[
                    "IDP"
                ]
            ),

        "IDR":
            float(
                identity[
                    "IDR"
                ]
            ),

        "IDTP":
            int(
                identity[
                    "IDTP"
                ]
            ),

        "IDFP":
            int(
                identity[
                    "IDFP"
                ]
            ),

        "IDFN":
            int(
                identity[
                    "IDFN"
                ]
            ),
    }


def write_sequence_csv(
    summaries: list[dict],
) -> None:
    fieldnames = [
        "sequence_name",
        "chronological_image_frames",
        "xml_present_frames",
        "xml_omitted_frames",
        "active_mat_observations",
        "primary_trajectories",
        "primary_mat_observations",
        "raw_primary_predictions",
        "degenerate_predictions",
        "positive_area_predictions",
        "car_tracker_input",
        "bus_tracker_input",
        "car_tracker_outputs",
        "bus_tracker_outputs",
        "car_HOTA_mean",
        "bus_HOTA_mean",
        "car_IDF1",
        "bus_IDF1",
        "pipeline_fps",
    ]

    with SEQUENCE_CSV_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=
                fieldnames,
        )

        writer.writeheader()

        for summary in summaries:
            writer.writerow({
                "sequence_name":
                    summary[
                        "sequence_name"
                    ],

                "chronological_image_frames":
                    summary[
                        "chronological_image_frames"
                    ],

                "xml_present_frames":
                    summary[
                        "xml_present_frames"
                    ],

                "xml_omitted_frames":
                    summary[
                        "xml_omitted_frames"
                    ],

                "active_mat_observations":
                    summary[
                        "active_mat_observations"
                    ],

                "primary_trajectories":
                    summary[
                        "primary_trajectories"
                    ],

                "primary_mat_observations":
                    summary[
                        "primary_mat_observations"
                    ],

                "raw_primary_predictions":
                    summary[
                        "counts"
                    ][
                        "raw_primary_predictions"
                    ],

                "degenerate_predictions":
                    summary[
                        "counts"
                    ][
                        "degenerate_predictions"
                    ],

                "positive_area_predictions":
                    summary[
                        "counts"
                    ][
                        "positive_area_predictions"
                    ],

                "car_tracker_input":
                    summary[
                        "counts"
                    ][
                        "tracker_input"
                    ][
                        "car"
                    ],

                "bus_tracker_input":
                    summary[
                        "counts"
                    ][
                        "tracker_input"
                    ][
                        "bus"
                    ],

                "car_tracker_outputs":
                    summary[
                        "counts"
                    ][
                        "tracker_outputs"
                    ][
                        "car"
                    ],

                "bus_tracker_outputs":
                    summary[
                        "counts"
                    ][
                        "tracker_outputs"
                    ][
                        "bus"
                    ],

                "car_HOTA_mean":
                    summary[
                        "metrics"
                    ][
                        "car"
                    ][
                        "HOTA_mean"
                    ],

                "bus_HOTA_mean":
                    summary[
                        "metrics"
                    ][
                        "bus"
                    ][
                        "HOTA_mean"
                    ],

                "car_IDF1":
                    summary[
                        "metrics"
                    ][
                        "car"
                    ][
                        "IDF1"
                    ],

                "bus_IDF1":
                    summary[
                        "metrics"
                    ][
                        "bus"
                    ][
                        "IDF1"
                    ],

                "pipeline_fps":
                    summary[
                        "pipeline_fps"
                    ],
            })


def run_full(
    *,
    resume: bool,
) -> None:
    d045 = verify_d045()

    dependency_hashes = (
        verify_dependency_hashes()
    )

    checkpoint_provenance = (
        verify_inference_provenance(
            CHECKPOINT
        )
    )

    tracker_provenance = (
        verify_bytetrack_provenance()
    )

    metric_provenance = (
        verify_tracking_metric_provenance()
    )

    xml_files, layout = (
        audit_train_layout()
    )

    if OUTPUT_ROOT.exists():
        if not resume:
            raise RuntimeError(
                "EXP-035 output directory already exists. "
                "Use --resume only for an interrupted run."
            )
    else:
        if resume:
            raise RuntimeError(
                "--resume requested but EXP-035 output "
                "directory does not exist."
            )

        OUTPUT_ROOT.mkdir(
            parents=True,
            exist_ok=False,
        )

        SEQUENCE_ROOT.mkdir(
            parents=True,
            exist_ok=False,
        )

        metadata = {
            "experiment_id":
                EXPERIMENT_ID,

            "created_utc":
                datetime.now(
                    timezone.utc
                ).isoformat(),

            "status":
                "RUNNING",

            "held_out_test_accessed":
                False,

            "target_label_tuning":
                False,

            "d045_sha256":
                EXPECTED_D045_SHA256,

            "checkpoint":
                checkpoint_provenance,

            "dependency_hashes":
                dependency_hashes,

            "tracker_provenance":
                tracker_provenance,

            "metric_provenance":
                metric_provenance,

            "hardware":
                hardware_metadata(),

            "layout":
                layout,

            "protocol":
                d045,
        }

        json_dump(
            METADATA_PATH,
            metadata,
        )

    if not METADATA_PATH.is_file():
        raise RuntimeError(
            "Missing EXP-035 run metadata."
        )

    metadata = json.loads(
        METADATA_PATH.read_text(
            encoding="utf-8"
        )
    )

    if (
        metadata.get(
            "experiment_id"
        )
        != EXPERIMENT_ID
    ):
        raise RuntimeError(
            "Existing metadata experiment mismatch."
        )

    if (
        metadata.get(
            "d045_sha256"
        )
        != EXPECTED_D045_SHA256
    ):
        raise RuntimeError(
            "Existing metadata D045 mismatch."
        )

    sequence_summaries = []

    per_class_sequence_metrics = {
        "car": {},
        "bus": {},
    }

    for sequence_index, xml_path in enumerate(
        xml_files,
        start=1,
    ):
        sequence_name = (
            xml_path.stem
        )

        npz_path, json_path = (
            sequence_artifact_paths(
                sequence_name
            )
        )

        has_artifact = (
            npz_path.exists()
            or json_path.exists()
        )

        if has_artifact:
            if not resume:
                raise RuntimeError(
                    "Existing sequence artifact detected: "
                    f"{sequence_name}"
                )

            payload, summary = (
                load_sequence_artifact(
                    sequence_name
                )
            )

            metrics = (
                evaluate_saved_sequence(
                    xml_path,
                    payload,
                )
            )

            print(
                f"[{sequence_index}/{len(xml_files)}] "
                f"RESUME VERIFIED: {sequence_name}"
            )
        else:
            print(
                f"[{sequence_index}/{len(xml_files)}] "
                f"RUNNING: {sequence_name}"
            )

            (
                payload,
                summary,
                metrics,
            ) = run_sequence(
                xml_path
            )

            save_sequence_artifact(
                sequence_name,
                payload,
                summary,
            )

            print(
                f"[{sequence_index}/{len(xml_files)}] "
                f"SAVED: {sequence_name}"
            )

        sequence_summaries.append(
            summary
        )

        for class_name in (
            "car",
            "bus",
        ):
            per_class_sequence_metrics[
                class_name
            ][
                sequence_name
            ] = metrics[
                class_name
            ]

    total_raw_primary = sum(
        int(
            summary[
                "counts"
            ][
                "raw_primary_predictions"
            ]
        )
        for summary
        in sequence_summaries
    )

    total_degenerate = sum(
        int(
            summary[
                "counts"
            ][
                "degenerate_predictions"
            ]
        )
        for summary
        in sequence_summaries
    )

    total_positive_area = sum(
        int(
            summary[
                "counts"
            ][
                "positive_area_predictions"
            ]
        )
        for summary
        in sequence_summaries
    )

    if (
        total_raw_primary
        != EXPECTED_EXP034_RAW_PRIMARY_PREDS
    ):
        raise RuntimeError(
            "Frozen detector raw-primary reproduction mismatch: "
            f"expected {EXPECTED_EXP034_RAW_PRIMARY_PREDS}, "
            f"got {total_raw_primary}"
        )

    if (
        total_degenerate
        != EXPECTED_EXP034_DEGENERATE_PREDS
    ):
        raise RuntimeError(
            "Frozen D043 degenerate-count reproduction mismatch: "
            f"expected {EXPECTED_EXP034_DEGENERATE_PREDS}, "
            f"got {total_degenerate}"
        )

    if (
        total_positive_area
        != EXPECTED_EXP034_POSITIVE_AREA_PREDS
    ):
        raise RuntimeError(
            "Frozen D043 positive-area reproduction mismatch: "
            f"expected {EXPECTED_EXP034_POSITIVE_AREA_PREDS}, "
            f"got {total_positive_area}"
        )

    per_class_aggregates = {
        class_name:
            combine_sequence_metric_results(
                per_class_sequence_metrics[
                    class_name
                ]
            )

        for class_name
        in (
            "car",
            "bus",
        )
    }

    overall = (
        combine_classes_detection_averaged(
            per_class_aggregates
        )
    )

    total_gt_metric_dets = sum(
        int(
            result.num_gt_dets
        )
        for class_name
        in (
            "car",
            "bus",
        )
        for result
        in per_class_sequence_metrics[
            class_name
        ].values()
    )

    if (
        total_gt_metric_dets
        != EXPECTED_PRIMARY_MAT_OBSERVATIONS
    ):
        raise RuntimeError(
            "Tracking metric GT total mismatch: "
            f"expected {EXPECTED_PRIMARY_MAT_OBSERVATIONS}, "
            f"got {total_gt_metric_dets}"
        )

    chronological_frames = sum(
        int(
            summary[
                "chronological_image_frames"
            ]
        )
        for summary
        in sequence_summaries
    )

    metric_frames = sum(
        int(
            summary[
                "xml_present_frames"
            ]
        )
        for summary
        in sequence_summaries
    )

    wall_seconds = sum(
        float(
            summary[
                "pipeline_wall_seconds"
            ]
        )
        for summary
        in sequence_summaries
    )

    final = {
        "experiment_id":
            EXPERIMENT_ID,

        "status":
            "COMPLETE",

        "completed_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "held_out_test_accessed":
            False,

        "target_label_tuning":
            False,

        "d045_sha256":
            EXPECTED_D045_SHA256,

        "checkpoint_sha256":
            EXPECTED_CHECKPOINT_SHA256,

        "sequence_count":
            len(
                sequence_summaries
            ),

        "chronological_image_frames":
            chronological_frames,

        "evaluated_xml_present_frames":
            metric_frames,

        "xml_omitted_frames":
            (
                chronological_frames
                - metric_frames
            ),

        "tracking_gt_observations":
            total_gt_metric_dets,

        "detector_reproduction": {
            "raw_primary_predictions":
                total_raw_primary,

            "degenerate_predictions":
                total_degenerate,

            "positive_area_predictions":
                total_positive_area,
        },

        "tracker_accounting": {
            class_name: {
                "input":
                    sum(
                        int(
                            summary[
                                "counts"
                            ][
                                "tracker_input"
                            ][
                                class_name
                            ]
                        )
                        for summary
                        in sequence_summaries
                    ),

                "high":
                    sum(
                        int(
                            summary[
                                "counts"
                            ][
                                "tracker_high"
                            ][
                                class_name
                            ]
                        )
                        for summary
                        in sequence_summaries
                    ),

                "low":
                    sum(
                        int(
                            summary[
                                "counts"
                            ][
                                "tracker_low"
                            ][
                                class_name
                            ]
                        )
                        for summary
                        in sequence_summaries
                    ),

                "below_or_equal_low":
                    sum(
                        int(
                            summary[
                                "counts"
                            ][
                                "tracker_below_or_equal_low"
                            ][
                                class_name
                            ]
                        )
                        for summary
                        in sequence_summaries
                    ),

                "outputs":
                    sum(
                        int(
                            summary[
                                "counts"
                            ][
                                "tracker_outputs"
                            ][
                                class_name
                            ]
                        )
                        for summary
                        in sequence_summaries
                    ),
            }

            for class_name
            in (
                "car",
                "bus",
            )
        },

        "per_class": {
            class_name:
                aggregate_metric_headline(
                    per_class_aggregates[
                        class_name
                    ]
                )

            for class_name
            in (
                "car",
                "bus",
            )
        },

        "overall_primary_detection_averaged":
            aggregate_metric_headline(
                overall
            ),

        "pipeline_wall_seconds_sum":
            wall_seconds,

        "aggregate_pipeline_fps":
            (
                float(
                    chronological_frames
                    / wall_seconds
                )
                if wall_seconds > 0
                else None
            ),
    }

    json_dump(
        FINAL_METRICS_PATH,
        final,
    )

    write_sequence_csv(
        sequence_summaries
    )

    metadata[
        "status"
    ] = "COMPLETE"

    metadata[
        "completed_utc"
    ] = final[
        "completed_utc"
    ]

    json_dump(
        METADATA_PATH,
        metadata,
    )

    print()
    print(
        "EXP035_COMPLETE=PASS"
    )

    print(
        "SEQUENCES=",
        final[
            "sequence_count"
        ],
    )

    print(
        "CHRONOLOGICAL_IMAGE_FRAMES=",
        final[
            "chronological_image_frames"
        ],
    )

    print(
        "EVALUATED_XML_PRESENT_FRAMES=",
        final[
            "evaluated_xml_present_frames"
        ],
    )

    print(
        "TRACKING_GT_OBSERVATIONS=",
        final[
            "tracking_gt_observations"
        ],
    )

    print(
        "OVERALL_HOTA_MEAN=",
        final[
            "overall_primary_detection_averaged"
        ][
            "HOTA_mean"
        ],
    )

    print(
        "OVERALL_DETA_MEAN=",
        final[
            "overall_primary_detection_averaged"
        ][
            "DetA_mean"
        ],
    )

    print(
        "OVERALL_ASSA_MEAN=",
        final[
            "overall_primary_detection_averaged"
        ][
            "AssA_mean"
        ],
    )

    print(
        "OVERALL_MOTA=",
        final[
            "overall_primary_detection_averaged"
        ][
            "MOTA"
        ],
    )

    print(
        "OVERALL_IDF1=",
        final[
            "overall_primary_detection_averaged"
        ][
            "IDF1"
        ],
    )

    print(
        "AGGREGATE_PIPELINE_FPS=",
        final[
            "aggregate_pipeline_fps"
        ],
    )

    print(
        "HELD_OUT_TEST_ACCESSED=False"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "EXP-035 frozen source-only "
            "UA-DETRAC ByteTrack baseline."
        )
    )

    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help=(
            "Verify frozen protocol, environment, "
            "Train layout, and tracking-GT invariants "
            "without running detector inference."
        ),
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume only from complete sequence-boundary "
            "artifacts belonging to this frozen experiment."
        ),
    )

    args = parser.parse_args()

    if (
        args.preflight_only
        and args.resume
    ):
        raise RuntimeError(
            "--preflight-only and --resume "
            "cannot be combined."
        )

    if args.preflight_only:
        preflight()
        return

    run_full(
        resume=
            args.resume
    )


if __name__ == "__main__":
    main()
