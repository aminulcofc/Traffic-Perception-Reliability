from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import scripts.run_exp035.run_exp035 as exp035

from src.ua_detrac.annotations import (
    parse_sequence_xml,
)
from src.ua_detrac.evaluator import (
    aggregate_sequence_results,
    evaluate_sequence_predictions,
)
from src.ua_detrac.metrics import (
    summarize_ap,
)

from scripts.run_exp034.d043_policy import (
    filter_degenerate_postclip_predictions,
)
from scripts.run_exp035.tracking_adapter import (
    PerClassByteTrack,
)
from scripts.run_exp036.unfused_inference import (
    load_unfused_source_model,
    predict_primary_frame_unfused,
    verify_unfused_structure,
)


EXPERIMENT_ID = (
    "EXP-036C_YOLO11s_UADETRAC_Train_"
    "UnfusedSourceOnly_Control"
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

XML_ROOT = (
    DATA_ROOT
    / "DETRAC-Annos"
    / "Train-XML"
    / "DETRAC-Train-Annotations-XML"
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


D042_PATH = (
    PROJECT_ROOT
    / "docs"
    / "project_management"
    / "UA-DETRAC-D042.md"
)

D043_PATH = (
    PROJECT_ROOT
    / "docs"
    / "project_management"
    / "UA-DETRAC-D043-DEGENERATE-PREDICTION-POLICY.md"
)

D045_PATH = (
    PROJECT_ROOT
    / "docs"
    / "project_management"
    / "UA-DETRAC-D045.json"
)

D048_PATH = (
    PROJECT_ROOT
    / "docs"
    / "project_management"
    / "UA-DETRAC-D048.json"
)

D050_PATH = (
    PROJECT_ROOT
    / "docs"
    / "project_management"
    / "UA-DETRAC-D050.json"
)


EXPECTED_SHA256 = {
    "checkpoint":
        "D870EB51EFB7815FE73F4169924134CCE5AF12BD5714F605AF519C01DD28BA4A",

    "d042":
        "F54462D6DFF55E356958FDEA224F3CDBA9775CFCB6197179B965D3E32450D080",

    "d043":
        "C749856FF072FAF93D75E6CAAAF7ED29095F7BCF09B88A4635FF18207295E78E",

    "d045":
        "80DA21835ED5641D9470B4047F603C496432F152576CD8A11B6561577554CD76",

    "d048":
        "A5A9EFEE9B7C7E9E39E70DAC39335DAD2B950645E76FD05579FCE9E6F1715027",

    "d050":
        "115CE86197321E9B12E833A9C9B55469177D48D17B3E361B3B08DE4319958E93",

    "d043_policy":
        "1619B107F2971CCDF6C86C20B7E75B18AE874E4295060EDCFA79CBB7D010DD1F",

    "exp035_runner":
        "540D50DFF05DF34E794CD00040F9A317A1BA341F8DB4FE074C41C335E6BE3739",

    "tracking_gt":
        "5F276BB4F69445D367B45CA4241F9AD2FD43C16ABC57C44C6E2541D082FA46A3",

    "tracking_adapter":
        "A42392F2B5F9217DE61C221AA5AF760B9373A63103F2D156195C72E83976F3DB",

    "tracking_metrics":
        "9D925FAFB071E3B88295317515BE8144289EE72957194F01241DC9DAF50704A3",

    "unfused_inference":
        "66BF0C7F6BFEC1D9A81A87D5458DCA038635B9F120B0C25AB5AF2AD271E77A3E",
}


EXPECTED_TRAIN_SEQUENCE_COUNT = 60
EXPECTED_TRAIN_IMAGE_FRAMES = 83791
EXPECTED_XML_PRESENT_FRAMES = 82085
EXPECTED_XML_OMITTED_FRAMES = 1706
EXPECTED_PRIMARY_GT = 537504
EXPECTED_TRACKING_GT_OBSERVATIONS = 520012

PRIMARY_CLASS_IDS = (
    0,
    1,
)

PRIMARY_CLASS_NAMES = {
    0: "car",
    1: "bus",
}


def sha256_file(
    path: Path,
) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def to_jsonable(value):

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
            str(k):
                to_jsonable(v)
            for k, v
            in value.items()
        }

    if isinstance(
        value,
        (list, tuple),
    ):
        return [
            to_jsonable(x)
            for x
            in value
        ]

    return value


def json_dump(
    path: Path,
    obj,
) -> None:

    path.write_text(
        json.dumps(
            to_jsonable(
                obj
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def synchronize_cuda() -> None:

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def verify_hash(
    path: Path,
    expected: str,
    label: str,
) -> str:

    if not path.is_file():
        raise FileNotFoundError(
            path
        )

    actual = sha256_file(
        path
    )

    if actual != expected:
        raise RuntimeError(
            f"{label} SHA256 mismatch: "
            f"expected {expected}, got {actual}"
        )

    return actual


def verify_frozen_inputs() -> dict:

    files = {
        "checkpoint":
            CHECKPOINT,

        "d042":
            D042_PATH,

        "d043":
            D043_PATH,

        "d045":
            D045_PATH,

        "d048":
            D048_PATH,

        "d050":
            D050_PATH,

        "d043_policy":
            (
                PROJECT_ROOT
                / "scripts"
                / "run_exp034"
                / "d043_policy.py"
            ),

        "exp035_runner":
            (
                PROJECT_ROOT
                / "scripts"
                / "run_exp035"
                / "run_exp035.py"
            ),

        "tracking_gt":
            (
                PROJECT_ROOT
                / "scripts"
                / "run_exp035"
                / "tracking_gt.py"
            ),

        "tracking_adapter":
            (
                PROJECT_ROOT
                / "scripts"
                / "run_exp035"
                / "tracking_adapter.py"
            ),

        "tracking_metrics":
            (
                PROJECT_ROOT
                / "scripts"
                / "run_exp035"
                / "tracking_metrics.py"
            ),

        "unfused_inference":
            (
                PROJECT_ROOT
                / "scripts"
                / "run_exp036"
                / "unfused_inference.py"
            ),
    }

    observed = {}

    for label, file_path in files.items():

        observed[
            label
        ] = verify_hash(
            file_path,
            EXPECTED_SHA256[
                label
            ],
            label,
        )

    return observed


def audit_train_layout() -> tuple[
    list[Path],
    dict,
]:

    if not XML_ROOT.is_dir():
        raise FileNotFoundError(
            XML_ROOT
        )

    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(
            IMAGE_ROOT
        )

    xml_files = sorted(
        XML_ROOT.glob(
            "MVI_*.xml"
        )
    )

    total_images = 0
    total_xml_present = 0
    total_primary_gt = 0

    sequence_rows = []

    for xml_path in xml_files:

        sequence_name = (
            xml_path.stem
        )

        image_dir = (
            IMAGE_ROOT
            / sequence_name
        )

        images = (
            exp035.ordered_images(
                image_dir
            )
        )

        annotations = (
            parse_sequence_xml(
                xml_path
            )
        )

        image_count = len(
            images
        )

        xml_present = len(
            annotations
            .xml_present_frames
        )

        primary_gt = len(
            annotations
            .primary_ground_truth
        )

        total_images += (
            image_count
        )

        total_xml_present += (
            xml_present
        )

        total_primary_gt += (
            primary_gt
        )

        sequence_rows.append({
            "sequence_name":
                sequence_name,

            "image_frames":
                image_count,

            "xml_present_frames":
                xml_present,

            "xml_omitted_frames":
                (
                    image_count
                    - xml_present
                ),

            "primary_gt_count":
                primary_gt,
        })

    observed = {
        "sequence_count":
            len(
                xml_files
            ),

        "chronological_image_frames":
            total_images,

        "xml_present_frames":
            total_xml_present,

        "xml_omitted_frames":
            (
                total_images
                - total_xml_present
            ),

        "primary_gt_count":
            total_primary_gt,

        "sequences":
            sequence_rows,
    }

    expected = {
        "sequence_count":
            EXPECTED_TRAIN_SEQUENCE_COUNT,

        "chronological_image_frames":
            EXPECTED_TRAIN_IMAGE_FRAMES,

        "xml_present_frames":
            EXPECTED_XML_PRESENT_FRAMES,

        "xml_omitted_frames":
            EXPECTED_XML_OMITTED_FRAMES,

        "primary_gt_count":
            EXPECTED_PRIMARY_GT,
    }

    for key, expected_value in expected.items():

        if (
            observed[
                key
            ]
            != expected_value
        ):
            raise RuntimeError(
                f"Train layout mismatch for {key}: "
                f"expected {expected_value}, "
                f"got {observed[key]}"
            )

    return (
        xml_files,
        observed,
    )


def hardware_metadata() -> dict:

    return {
        "python":
            sys.version,

        "platform":
            platform.platform(),

        "torch_version":
            torch.__version__,

        "torchvision_version":
            (
                sys.modules[
                    "torchvision"
                ].__version__
                if "torchvision"
                in sys.modules
                else None
            ),

        "cuda_available":
            torch.cuda.is_available(),

        "torch_cuda_version":
            torch.version.cuda,

        "gpu_name":
            (
                torch.cuda
                .get_device_name(
                    0
                )
                if torch.cuda
                .is_available()
                else None
            ),
    }


def new_track_lists() -> dict:

    return {
        class_name: {
            "frame_nums": [],
            "boxes": [],
            "track_ids": [],
            "confidences": [],
        }
        for class_name
        in (
            "car",
            "bus",
        )
    }


def append_track_outputs(
    track_lists: dict,
    frame_num: int,
    frame_tracking,
    tracker_counts: dict,
) -> None:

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

        tracker_counts[
            class_name
        ][
            "input"
        ] += int(
            class_result
            .input_detection_count
        )

        n_output = len(
            class_result
            .output_track_ids
        )

        tracker_counts[
            class_name
        ][
            "output"
        ] += int(
            n_output
        )

        if not n_output:
            continue

        track_lists[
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

        track_lists[
            class_name
        ][
            "boxes"
        ].append(
            class_result
            .output_boxes
        )

        track_lists[
            class_name
        ][
            "track_ids"
        ].append(
            class_result
            .output_track_ids
        )

        track_lists[
            class_name
        ][
            "confidences"
        ].append(
            class_result
            .output_confidences
        )


def run_sequence(
    xml_path: Path,
):

    sequence_name = (
        xml_path.stem
    )

    image_dir = (
        IMAGE_ROOT
        / sequence_name
    )

    images = (
        exp035.ordered_images(
            image_dir
        )
    )

    annotations = (
        parse_sequence_xml(
            xml_path
        )
    )

    eligible_frames = set(
        int(x)
        for x
        in annotations
        .xml_present_frames
    )

    print()
    print(
        "=" * 80
    )

    print(
        "SEQUENCE=",
        sequence_name,
    )

    print(
        "CHRONOLOGICAL_FRAMES=",
        len(
            images
        ),
    )

    print(
        "XML_PRESENT_FRAMES=",
        len(
            eligible_frames
        ),
    )

    print(
        "MODEL_RESET=SOURCE_EXP001_UNFUSED"
    )

    print(
        "TRACKER_RESET=PER_CLASS_BYTETRACK"
    )

    print(
        "=" * 80
    )


    load_start = (
        time.perf_counter()
    )

    (
        wrapper,
        model,
        structure_before,
    ) = (
        load_unfused_source_model(
            CHECKPOINT,
            device="cuda:0",
        )
    )

    model_load_seconds = (
        time.perf_counter()
        - load_start
    )

    if wrapper.predictor is not None:
        raise RuntimeError(
            "Predictor unexpectedly created "
            "during sequence reset."
        )


    tracker = PerClassByteTrack(
        class_ids=
            PRIMARY_CLASS_IDS
    )


    predictions_by_frame = {}

    track_lists = (
        new_track_lists()
    )

    tracker_counts = {
        class_name: {
            "input": 0,
            "output": 0,
        }
        for class_name
        in (
            "car",
            "bus",
        )
    }


    source_prediction_count = 0
    raw_primary_count = 0
    degenerate_count = 0
    positive_area_count = 0

    inference_seconds = 0.0


    synchronize_cuda()

    pipeline_start = (
        time.perf_counter()
    )


    for index, image_path in enumerate(
        images,
        start=1,
    ):

        frame_num = (
            exp035.frame_number(
                image_path
            )
        )


        synchronize_cuda()

        inference_start = (
            time.perf_counter()
        )

        prediction = (
            predict_primary_frame_unfused(
                model,
                image_path,
                device="cuda:0",
            )
        )

        synchronize_cuda()

        inference_seconds += (
            time.perf_counter()
            - inference_start
        )


        if (
            prediction[
                "original_shape"
            ]
            != exp035
            .EXPECTED_ORIG_SHAPE
        ):
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "unexpected original image shape."
            )


        source_prediction_count += int(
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


        if (
            filtered
            .raw_primary_prediction_count
            != int(
                prediction[
                    "primary_prediction_count"
                ]
            )
        ):
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "D043 raw-primary accounting mismatch."
            )


        raw_primary_count += int(
            filtered
            .raw_primary_prediction_count
        )

        degenerate_count += int(
            filtered
            .degenerate_postclip_count
        )

        positive_area_count += int(
            filtered
            .positive_area_prediction_count
        )


        if frame_num in eligible_frames:

            predictions_by_frame[
                frame_num
            ] = {
                "boxes":
                    filtered.boxes,

                "confidences":
                    filtered.confidences,

                "classes":
                    filtered.classes,
            }


        frame_tracking = (
            tracker.update(
                filtered.boxes,
                filtered.confidences,
                filtered.classes,
                orig_shape=
                    exp035
                    .EXPECTED_ORIG_SHAPE,
            )
        )


        append_track_outputs(
            track_lists,
            frame_num,
            frame_tracking,
            tracker_counts,
        )


        if (
            index == 1
            or index % 100 == 0
            or index == len(
                images
            )
        ):
            print(
                f"{sequence_name}: "
                f"{index}/{len(images)}"
            )


    synchronize_cuda()

    pipeline_wall_seconds = (
        time.perf_counter()
        - pipeline_start
    )


    if (
        raw_primary_count
        != degenerate_count
        + positive_area_count
    ):
        raise RuntimeError(
            f"{sequence_name}: "
            "D043 accounting invariant failed."
        )


    detection_result = (
        evaluate_sequence_predictions(
            annotations,
            predictions_by_frame,
        )
    )

    if (
        int(
            detection_result[
                "evaluated_frames"
            ]
        )
        != len(
            eligible_frames
        )
    ):
        raise RuntimeError(
            f"{sequence_name}: "
            "detection evaluator frame mismatch."
        )


    tracking_payload = (
        exp035.finalize_payload(
            track_lists
        )
    )

    tracking_metrics = (
        exp035.evaluate_saved_sequence(
            xml_path,
            tracking_payload,
        )
    )


    structure_after = (
        verify_unfused_structure(
            model
        )
    )


    if wrapper.predictor is not None:
        raise RuntimeError(
            f"{sequence_name}: "
            "predictor unexpectedly created."
        )


    if (
        structure_before[
            "batchnorm2d_count"
        ]
        != 81
        or structure_after[
            "batchnorm2d_count"
        ]
        != 81
    ):
        raise RuntimeError(
            f"{sequence_name}: "
            "unfused BN structure changed."
        )


    if (
        structure_before[
            "cv3_parameter_tensor_count"
        ]
        != 42
        or structure_after[
            "cv3_parameter_tensor_count"
        ]
        != 42
    ):
        raise RuntimeError(
            f"{sequence_name}: "
            "cv3 tensor structure changed."
        )


    summary = {
        "experiment_id":
            EXPERIMENT_ID,

        "sequence_name":
            sequence_name,

        "model_reset":
            "SOURCE_EXP001_UNFUSED_PER_SEQUENCE",

        "tracker_reset":
            "PER_CLASS_BYTETRACK_PER_SEQUENCE",

        "chronological_image_frames":
            len(
                images
            ),

        "xml_present_frames":
            len(
                eligible_frames
            ),

        "xml_omitted_frames":
            (
                len(
                    images
                )
                - len(
                    eligible_frames
                )
            ),

        "evaluated_frames":
            int(
                detection_result[
                    "evaluated_frames"
                ]
            ),

        "primary_gt_count":
            int(
                detection_result[
                    "primary_gt_count"
                ]
            ),

        "retained_predictions":
            int(
                detection_result[
                    "retained_predictions"
                ]
            ),

        "suppressed_predictions":
            int(
                detection_result[
                    "suppressed_predictions"
                ]
            ),

        "source_prediction_count_all_frames":
            source_prediction_count,

        "raw_primary_prediction_count_all_frames":
            raw_primary_count,

        "degenerate_postclip_count_all_frames":
            degenerate_count,

        "positive_area_prediction_count_all_frames":
            positive_area_count,

        "tracker_accounting":
            tracker_counts,

        "tracking_metrics": {
            class_name:
                exp035.metric_headline(
                    tracking_metrics[
                        class_name
                    ]
                )
            for class_name
            in (
                "car",
                "bus",
            )
        },

        "model_load_seconds":
            model_load_seconds,

        "inference_seconds_all_chronological_frames":
            inference_seconds,

        "inference_fps_all_chronological_frames":
            (
                len(
                    images
                )
                / inference_seconds
                if inference_seconds > 0
                else None
            ),

        "pipeline_wall_seconds":
            pipeline_wall_seconds,

        "pipeline_fps":
            (
                len(
                    images
                )
                / pipeline_wall_seconds
                if pipeline_wall_seconds > 0
                else None
            ),

        "unfused_structure": {
            "batchnorm2d_count":
                structure_after[
                    "batchnorm2d_count"
                ],

            "cv3_parameter_tensor_count":
                structure_after[
                    "cv3_parameter_tensor_count"
                ],

            "predictor_created":
                False,
        },
    }


    del tracker
    del model
    del wrapper

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


    return (
        detection_result,
        tracking_payload,
        summary,
        tracking_metrics,
    )


def save_sequence_result(
    sequence_name: str,
    detection_result: dict,
    tracking_payload: dict,
    summary: dict,
) -> None:

    SEQUENCE_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    detection_path = (
        SEQUENCE_ROOT
        / f"{sequence_name}.detection.npz"
    )

    tracking_path = (
        SEQUENCE_ROOT
        / f"{sequence_name}.tracking.npz"
    )

    summary_path = (
        SEQUENCE_ROOT
        / f"{sequence_name}.json"
    )


    np.savez_compressed(
        detection_path,

        correct=np.asarray(
            detection_result[
                "correct"
            ],
            dtype=bool,
        ),

        confidences=np.asarray(
            detection_result[
                "confidences"
            ],
            dtype=np.float32,
        ),

        pred_classes=np.asarray(
            detection_result[
                "pred_classes"
            ],
            dtype=np.float32,
        ),

        target_classes=np.asarray(
            detection_result[
                "target_classes"
            ],
            dtype=np.float32,
        ),
    )


    np.savez_compressed(
        tracking_path,
        **{
            key:
                np.asarray(
                    value
                )
            for key, value
            in tracking_payload.items()
        },
    )


    json_dump(
        summary_path,
        summary,
    )


def load_sequence_result(
    xml_path: Path,
):

    sequence_name = (
        xml_path.stem
    )

    detection_path = (
        SEQUENCE_ROOT
        / f"{sequence_name}.detection.npz"
    )

    tracking_path = (
        SEQUENCE_ROOT
        / f"{sequence_name}.tracking.npz"
    )

    summary_path = (
        SEQUENCE_ROOT
        / f"{sequence_name}.json"
    )


    if not (
        detection_path.is_file()
        and tracking_path.is_file()
        and summary_path.is_file()
    ):
        raise RuntimeError(
            f"Incomplete resume artifact: "
            f"{sequence_name}"
        )


    summary = json.loads(
        summary_path.read_text(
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
            f"{sequence_name}: "
            "resume experiment mismatch."
        )


    detection_arrays = np.load(
        detection_path,
        allow_pickle=False,
    )


    detection_result = {
        "sequence_name":
            sequence_name,

        "evaluated_frames":
            int(
                summary[
                    "evaluated_frames"
                ]
            ),

        "frames_with_predictions":
            None,

        "primary_gt_count":
            int(
                summary[
                    "primary_gt_count"
                ]
            ),

        "retained_predictions":
            int(
                summary[
                    "retained_predictions"
                ]
            ),

        "suppressed_predictions":
            int(
                summary[
                    "suppressed_predictions"
                ]
            ),

        "correct":
            detection_arrays[
                "correct"
            ],

        "confidences":
            detection_arrays[
                "confidences"
            ],

        "pred_classes":
            detection_arrays[
                "pred_classes"
            ],

        "target_classes":
            detection_arrays[
                "target_classes"
            ],
    }


    tracking_arrays = np.load(
        tracking_path,
        allow_pickle=False,
    )

    tracking_payload = {
        key:
            tracking_arrays[
                key
            ]
        for key
        in tracking_arrays.files
    }


    tracking_metrics = (
        exp035.evaluate_saved_sequence(
            xml_path,
            tracking_payload,
        )
    )


    return (
        detection_result,
        tracking_payload,
        summary,
        tracking_metrics,
    )


def write_sequence_csv(
    summaries: list[dict],
) -> None:

    fields = [
        "sequence_name",
        "chronological_image_frames",
        "xml_present_frames",
        "xml_omitted_frames",
        "evaluated_frames",
        "primary_gt_count",
        "retained_predictions",
        "suppressed_predictions",
        "source_prediction_count_all_frames",
        "raw_primary_prediction_count_all_frames",
        "degenerate_postclip_count_all_frames",
        "positive_area_prediction_count_all_frames",
        "model_load_seconds",
        "inference_seconds_all_chronological_frames",
        "inference_fps_all_chronological_frames",
        "pipeline_wall_seconds",
        "pipeline_fps",
    ]


    with SEQUENCE_CSV_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=
                fields,
            extrasaction=
                "ignore",
        )

        writer.writeheader()

        for summary in summaries:
            writer.writerow(
                summary
            )


def preflight() -> tuple[
    list[Path],
    dict,
    dict,
]:

    frozen_hashes = (
        verify_frozen_inputs()
    )

    xml_files, layout = (
        audit_train_layout()
    )


    (
        wrapper,
        model,
        structure,
    ) = (
        load_unfused_source_model(
            CHECKPOINT,
            device="cuda:0",
        )
    )


    if wrapper.predictor is not None:
        raise RuntimeError(
            "Preflight unexpectedly "
            "created predictor."
        )


    if (
        structure[
            "batchnorm2d_count"
        ]
        != 81
    ):
        raise RuntimeError(
            "Preflight BN count mismatch."
        )


    if (
        structure[
            "cv3_parameter_tensor_count"
        ]
        != 42
    ):
        raise RuntimeError(
            "Preflight cv3 count mismatch."
        )


    del model
    del wrapper

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


    metadata = {
        "experiment_id":
            EXPERIMENT_ID,

        "status":
            "PREFLIGHT_PASS",

        "split":
            "UA-DETRAC Train only",

        "held_out_test_accessed":
            False,

        "target_label_tuning":
            False,

        "adaptation_enabled":
            False,

        "optimizer_created":
            False,

        "ema_teacher_created":
            False,

        "reliability_gate_used":
            False,

        "sequence_state_policy":
            (
                "reset source detector and "
                "both class-specific ByteTrack "
                "instances at each new sequence"
            ),

        "execution_graph":
            (
                "unfused EXP-001 DetectionModel; "
                "manual bit-exact Ultralytics preprocessing; "
                "torchvision-backed Ultralytics NMS; "
                "D043 positive-area filter; "
                "frozen EXP-035 ByteTrack/evaluation"
            ),

        "frozen_hashes":
            frozen_hashes,

        "train_layout":
            layout,

        "hardware":
            hardware_metadata(),
    }


    print(
        "EXPERIMENT_ID=",
        EXPERIMENT_ID,
    )

    print(
        "PREFLIGHT_SEQUENCE_COUNT=",
        layout[
            "sequence_count"
        ],
    )

    print(
        "PREFLIGHT_CHRONOLOGICAL_FRAMES=",
        layout[
            "chronological_image_frames"
        ],
    )

    print(
        "PREFLIGHT_XML_PRESENT_FRAMES=",
        layout[
            "xml_present_frames"
        ],
    )

    print(
        "PREFLIGHT_XML_OMITTED_FRAMES=",
        layout[
            "xml_omitted_frames"
        ],
    )

    print(
        "PREFLIGHT_PRIMARY_GT=",
        layout[
            "primary_gt_count"
        ],
    )

    print(
        "PREFLIGHT_BN_COUNT=",
        structure[
            "batchnorm2d_count"
        ],
    )

    print(
        "PREFLIGHT_CV3_TENSOR_COUNT=",
        structure[
            "cv3_parameter_tensor_count"
        ],
    )

    print(
        "HELD_OUT_TEST_ACCESSED=False"
    )

    print(
        "TARGET_LABEL_TUNING=False"
    )

    print(
        "EXP036C_PREFLIGHT=PASS"
    )


    return (
        xml_files,
        layout,
        metadata,
    )


def run_full(
    resume: bool,
) -> None:

    (
        xml_files,
        layout,
        metadata,
    ) = preflight()


    if OUTPUT_ROOT.exists():

        if not resume:
            raise RuntimeError(
                f"Output directory already exists: "
                f"{OUTPUT_ROOT}. "
                "Use --resume only for the same "
                "interrupted experiment."
            )

    else:

        OUTPUT_ROOT.mkdir(
            parents=True,
            exist_ok=False,
        )

        SEQUENCE_ROOT.mkdir(
            parents=True,
            exist_ok=False,
        )


    if METADATA_PATH.exists():

        existing = json.loads(
            METADATA_PATH.read_text(
                encoding="utf-8"
            )
        )

        if (
            existing.get(
                "experiment_id"
            )
            != EXPERIMENT_ID
        ):
            raise RuntimeError(
                "Existing metadata "
                "experiment mismatch."
            )

        if not resume:
            raise RuntimeError(
                "Metadata already exists."
            )

        metadata = existing

    else:

        metadata[
            "status"
        ] = "RUN_STARTED"

        metadata[
            "run_started_utc"
        ] = datetime.now(
            timezone.utc
        ).isoformat()

        json_dump(
            METADATA_PATH,
            metadata,
        )


    detection_results = []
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

        summary_path = (
            SEQUENCE_ROOT
            / f"{sequence_name}.json"
        )

        detection_path = (
            SEQUENCE_ROOT
            / f"{sequence_name}.detection.npz"
        )

        tracking_path = (
            SEQUENCE_ROOT
            / f"{sequence_name}.tracking.npz"
        )


        any_existing = any(
            path.exists()
            for path
            in (
                summary_path,
                detection_path,
                tracking_path,
            )
        )


        if any_existing:

            if not resume:
                raise RuntimeError(
                    f"Existing sequence artifact: "
                    f"{sequence_name}"
                )

            (
                detection_result,
                tracking_payload,
                summary,
                tracking_metrics,
            ) = load_sequence_result(
                xml_path
            )

            print(
                f"[{sequence_index}/"
                f"{len(xml_files)}] "
                f"RESUME VERIFIED: "
                f"{sequence_name}"
            )

        else:

            print(
                f"[{sequence_index}/"
                f"{len(xml_files)}] "
                f"RUNNING: "
                f"{sequence_name}"
            )

            (
                detection_result,
                tracking_payload,
                summary,
                tracking_metrics,
            ) = run_sequence(
                xml_path
            )

            save_sequence_result(
                sequence_name,
                detection_result,
                tracking_payload,
                summary,
            )

            print(
                f"[{sequence_index}/"
                f"{len(xml_files)}] "
                f"SAVED: "
                f"{sequence_name}"
            )


        detection_results.append(
            detection_result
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
            ] = (
                tracking_metrics[
                    class_name
                ]
            )


    detection_dataset = (
        aggregate_sequence_results(
            detection_results
        )
    )

    detection_metrics = (
        summarize_ap(
            detection_dataset[
                "correct"
            ],
            detection_dataset[
                "confidences"
            ],
            detection_dataset[
                "pred_classes"
            ],
            detection_dataset[
                "target_classes"
            ],
        )
    )


    per_class_aggregates = {
        class_name:
            exp035
            .combine_sequence_metric_results(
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


    overall_tracking = (
        exp035
        .combine_classes_detection_averaged(
            per_class_aggregates
        )
    )


    total_tracking_gt = sum(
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
        total_tracking_gt
        != EXPECTED_TRACKING_GT_OBSERVATIONS
    ):
        raise RuntimeError(
            "Tracking GT total mismatch: "
            f"expected "
            f"{EXPECTED_TRACKING_GT_OBSERVATIONS}, "
            f"got {total_tracking_gt}"
        )


    chronological_frames = sum(
        int(
            x[
                "chronological_image_frames"
            ]
        )
        for x
        in sequence_summaries
    )

    xml_present_frames = sum(
        int(
            x[
                "xml_present_frames"
            ]
        )
        for x
        in sequence_summaries
    )

    total_inference_seconds = sum(
        float(
            x[
                "inference_seconds_all_chronological_frames"
            ]
        )
        for x
        in sequence_summaries
    )

    total_pipeline_seconds = sum(
        float(
            x[
                "pipeline_wall_seconds"
            ]
        )
        for x
        in sequence_summaries
    )

    total_source_predictions = sum(
        int(
            x[
                "source_prediction_count_all_frames"
            ]
        )
        for x
        in sequence_summaries
    )

    total_raw_primary = sum(
        int(
            x[
                "raw_primary_prediction_count_all_frames"
            ]
        )
        for x
        in sequence_summaries
    )

    total_degenerate = sum(
        int(
            x[
                "degenerate_postclip_count_all_frames"
            ]
        )
        for x
        in sequence_summaries
    )

    total_positive_area = sum(
        int(
            x[
                "positive_area_prediction_count_all_frames"
            ]
        )
        for x
        in sequence_summaries
    )


    if (
        total_raw_primary
        != total_degenerate
        + total_positive_area
    ):
        raise RuntimeError(
            "Dataset-level D043 "
            "accounting invariant failed."
        )


    tracker_accounting = {
        class_name: {
            "input":
                sum(
                    int(
                        x[
                            "tracker_accounting"
                        ][
                            class_name
                        ][
                            "input"
                        ]
                    )
                    for x
                    in sequence_summaries
                ),

            "output":
                sum(
                    int(
                        x[
                            "tracker_accounting"
                        ][
                            class_name
                        ][
                            "output"
                        ]
                    )
                    for x
                    in sequence_summaries
                ),
        }
        for class_name
        in (
            "car",
            "bus",
        )
    }


    completed_utc = (
        datetime.now(
            timezone.utc
        ).isoformat()
    )


    final = {
        "experiment_id":
            EXPERIMENT_ID,

        "status":
            "COMPLETE",

        "completed_utc":
            completed_utc,

        "split":
            "UA-DETRAC Train only",

        "held_out_test_accessed":
            False,

        "target_label_tuning":
            False,

        "adaptation_enabled":
            False,

        "matched_control_for":
            "EXP-036",

        "d050_sha256":
            EXPECTED_SHA256[
                "d050"
            ],

        "checkpoint_sha256":
            EXPECTED_SHA256[
                "checkpoint"
            ],

        "unfused_inference_sha256":
            EXPECTED_SHA256[
                "unfused_inference"
            ],

        "sequence_count":
            len(
                sequence_summaries
            ),

        "chronological_image_frames":
            chronological_frames,

        "evaluated_xml_present_frames":
            xml_present_frames,

        "xml_omitted_frames":
            (
                chronological_frames
                - xml_present_frames
            ),

        "tracking_gt_observations":
            total_tracking_gt,

        "detector_accounting": {
            "source_predictions":
                total_source_predictions,

            "raw_primary_predictions":
                total_raw_primary,

            "degenerate_predictions":
                total_degenerate,

            "positive_area_predictions":
                total_positive_area,

            "retained_metric_predictions":
                int(
                    detection_dataset[
                        "retained_predictions"
                    ]
                ),

            "ignore_suppressed_predictions":
                int(
                    detection_dataset[
                        "suppressed_predictions"
                    ]
                ),
        },

        "detection_metrics":
            detection_metrics,

        "tracking_metrics": {
            "per_class": {
                class_name:
                    exp035
                    .aggregate_metric_headline(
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
                exp035
                .aggregate_metric_headline(
                    overall_tracking
                ),
        },

        "tracker_accounting":
            tracker_accounting,

        "detector_inference_seconds_sum":
            total_inference_seconds,

        "detector_inference_fps":
            (
                chronological_frames
                / total_inference_seconds
                if total_inference_seconds > 0
                else None
            ),

        "pipeline_wall_seconds_sum":
            total_pipeline_seconds,

        "aggregate_pipeline_fps":
            (
                chronological_frames
                / total_pipeline_seconds
                if total_pipeline_seconds > 0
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
    ] = completed_utc

    json_dump(
        METADATA_PATH,
        metadata,
    )


    overall = final[
        "tracking_metrics"
    ][
        "overall_primary_detection_averaged"
    ]


    print()
    print(
        "EXP036C_COMPLETE=PASS"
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
        "MAP50=",
        final[
            "detection_metrics"
        ][
            "map50"
        ],
    )

    print(
        "MAP70=",
        final[
            "detection_metrics"
        ][
            "map70"
        ],
    )

    print(
        "MAP75=",
        final[
            "detection_metrics"
        ][
            "map75"
        ],
    )

    print(
        "MAP50_95=",
        final[
            "detection_metrics"
        ][
            "map50_95"
        ],
    )

    print(
        "HOTA_MEAN=",
        overall[
            "HOTA_mean"
        ],
    )

    print(
        "DETA_MEAN=",
        overall[
            "DetA_mean"
        ],
    )

    print(
        "ASSA_MEAN=",
        overall[
            "AssA_mean"
        ],
    )

    print(
        "MOTA=",
        overall[
            "MOTA"
        ],
    )

    print(
        "IDF1=",
        overall[
            "IDF1"
        ],
    )

    print(
        "DETECTOR_INFERENCE_FPS=",
        final[
            "detector_inference_fps"
        ],
    )

    print(
        "AGGREGATE_PIPELINE_FPS=",
        final[
            "aggregate_pipeline_fps"
        ],
    )

    print(
        "TARGET_LABEL_TUNING=False"
    )

    print(
        "HELD_OUT_TEST_ACCESSED=False"
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "EXP-036C matched unfused "
            "source-only UA-DETRAC Train control."
        )
    )

    parser.add_argument(
        "--preflight-only",
        action="store_true",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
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
