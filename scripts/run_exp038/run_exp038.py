from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics.utils import nms, ops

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
from src.ua_detrac.inference import (
    FROZEN_INFERENCE_CONFIG,
    verify_source_model_taxonomy,
)

from scripts.run_exp034.d043_policy import (
    filter_degenerate_postclip_predictions,
)
from scripts.run_exp035.tracking_adapter import (
    PerClassByteTrack,
)
from scripts.run_exp036.unfused_inference import (
    load_unfused_source_model,
    preprocess_bgr_unfused,
    verify_unfused_structure,
)


EXPERIMENT_ID = "EXP-038"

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

D047_PATH = (
    PROJECT_ROOT
    / "docs"
    / "project_management"
    / "UA-DETRAC-D047.json"
)

D049_PATH = (
    PROJECT_ROOT
    / "docs"
    / "project_management"
    / "UA-DETRAC-D049.json"
)

EXP036C_FINAL_FREEZE_PATH = (
    PROJECT_ROOT
    / "docs"
    / "project_management"
    / "EXP-036C_FINAL_FREEZE_SUMMARY.json"
)

EXP036C_RUNNER_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "run_exp036"
    / "run_exp036c.py"
)

DECISION_LOG_PATH = (
    PROJECT_ROOT
    / "docs"
    / "project_management"
    / "backups"
    / "DECISION_LOG_PRE_D056_7999F344.md"
)

M3B_DIAGNOSTIC_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "milestone_3A_ctta"
    / "development"
    / "m3b_temporal_mechanics_diagnostic_FROZEN_7DA7054B.py"
)

M3C_DIAGNOSTIC_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "milestone_3A_ctta"
    / "development"
    / "m3c_gradient_conflict_safety_diagnostic_FROZEN_A43F5AAD.py"
)

EXP036_RUNNER_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "run_exp036"
    / "run_exp036.py"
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

    "d047":
        "65F2A7341DC8DB78880A0D2E55D0F680A13B6E2C45206A2F54F56307965B96BF",

    "d049":
        "6B4D629EEA9BA3FEA5FC73B0E8FB6ACF6EAF8BE7E4CE35E11A4FB352DEA3B748",

    "exp036c_final_freeze":
        "29696AA0EF2BCD73E27F0559DDCFCDB63DAB9E1FD64CE325D03A81339DE1ECCA",

    "exp036c_runner":
        "441F1209BB9BEAC4CCAD8D37BD778108AC3564A4A6B471FF4813F9908BCD3971",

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

    "decision_log_d055":
        "7999F344823196F8F223092916CD50924D510DCC32683338C5A12CA94122EC5E",

    "m3b_diagnostic":
        "7DA7054BF9EEFEDCA6DD82FCB487E15D55A4C6AEE41D838FF964375245404EAB",

    "m3c_diagnostic":
        "A43F5AAD26BA37E8B7CB160AE0BDC8FE698A4AAF3FE08665E819DCE4CDDCBEE1",

    "exp036_runner":
        "4051E5CFC14139E5292471E2F56C9F11585A1B9B8C2966E2405FF308F74D9DB6",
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

SOURCE_TO_PRIMARY = {
    0: 0,
    2: 1,
}

TAU_R = 0.7732236981391907
TOPK_R = 25
TOPK_T = 25

EVEN_FACTOR = 0.90
ODD_FACTOR = 1.10

ENTROPY_EPS = 1e-7
LOSS_EPS = 1e-12

EMA_ALPHA = 0.999

TRAINABLE_PREFIX = "model.23.cv3."
EXPECTED_TRAINABLE_TENSORS = 42
EXPECTED_TRAINABLE_PARAMS = 181004

ADAM_LR = 1e-5
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
ADAM_WEIGHT_DECAY = 0.0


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

        "d047":
            D047_PATH,

        "d049":
            D049_PATH,

        "exp036c_final_freeze":
            EXP036C_FINAL_FREEZE_PATH,

        "exp036c_runner":
            EXP036C_RUNNER_PATH,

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

        "decision_log_d055":
            DECISION_LOG_PATH,

        "m3b_diagnostic":
            M3B_DIAGNOSTIC_PATH,

        "m3c_diagnostic":
            M3C_DIAGNOSTIC_PATH,

        "exp036_runner":
            EXP036_RUNNER_PATH,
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




def predict_primary_frame_with_provenance(
    model,
    image_path: Path,
    device: str = "cuda:0",
) -> dict:
    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    verify_source_model_taxonomy(model)
    verify_unfused_structure(model)

    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image_bgr is None:
        raise RuntimeError(f"Failed to read image: {image_path}")

    tensor = preprocess_bgr_unfused(
        image_bgr,
        model,
        device=device,
    )

    config = FROZEN_INFERENCE_CONFIG

    with torch.no_grad():
        raw = model(tensor)

        detections_list, index_list = nms.non_max_suppression(
            raw,
            conf_thres=config.conf,
            iou_thres=config.nms_iou,
            classes=None,
            agnostic=config.agnostic_nms,
            max_det=config.max_det,
            nc=0,
            end2end=getattr(model, "end2end", False),
            rotated=False,
            return_idxs=True,
        )

        detections = detections_list[0].clone()
        nms_indices = index_list[0].clone()

        if len(detections) != len(nms_indices):
            raise RuntimeError("NMS detection/index length mismatch.")

        detections[:, :4] = ops.scale_boxes(
            tensor.shape[2:],
            detections[:, :4],
            image_bgr.shape,
        )

    source_boxes = detections[:, :4].detach().cpu().numpy().astype(np.float32)
    source_confidences = detections[:, 4].detach().cpu().numpy().astype(np.float32)
    source_classes = detections[:, 5].detach().cpu().numpy().astype(np.float32)
    i_nms = nms_indices.detach().cpu().numpy().astype(np.int64)

    source_class_ids = source_classes.astype(int)
    primary_mask = np.isin(
        source_class_ids,
        list(SOURCE_TO_PRIMARY),
    )

    boxes = source_boxes[primary_mask]
    confidences = source_confidences[primary_mask]
    classes = np.asarray(
        [
            SOURCE_TO_PRIMARY[class_id]
            for class_id in source_class_ids[primary_mask]
        ],
        dtype=np.float32,
    )
    i_primary = i_nms[primary_mask]

    return {
        "image_bgr": image_bgr,
        "boxes": boxes,
        "confidences": confidences,
        "classes": classes,
        "i_nms": i_nms,
        "i_primary": i_primary,
        "nms_count": int(len(i_nms)),
        "primary_count": int(len(i_primary)),
        "source_prediction_count": int(len(i_nms)),
        "primary_prediction_count": int(len(i_primary)),
        "original_shape": tuple(image_bgr.shape[:2]),
    }


def teacher_raw_scores(
    teacher,
    image_bgr: np.ndarray,
) -> torch.Tensor:
    x_clean = preprocess_bgr_unfused(
        image_bgr,
        teacher,
        device="cuda:0",
    )

    with torch.no_grad():
        teacher_out = teacher(x_clean)

    if (
        not isinstance(teacher_out, tuple)
        or len(teacher_out) < 2
        or not isinstance(teacher_out[1], dict)
        or "scores" not in teacher_out[1]
    ):
        raise RuntimeError("Teacher raw-score interface mismatch.")

    scores = teacher_out[1]["scores"]

    if (
        not torch.is_tensor(scores)
        or scores.ndim != 3
        or scores.shape[0] != 1
        or scores.shape[1] != 4
        or scores.shape[2] != 5040
    ):
        raise RuntimeError(
            f"Unexpected teacher score shape: {getattr(scores, 'shape', None)}"
        )

    return scores


def compute_frozen_reliability(
    assessor,
    image_bgr: np.ndarray,
) -> tuple[float, bool]:
    x_assessor = preprocess_bgr_unfused(
        image_bgr,
        assessor,
        device="cuda:0",
    )

    with torch.inference_mode():
        assessor_out = assessor(x_assessor)

        if (
            not isinstance(assessor_out, tuple)
            or len(assessor_out) < 1
        ):
            raise RuntimeError("Assessor raw interface mismatch.")

        assessor_pred = assessor_out[0]

        if (
            not torch.is_tensor(assessor_pred)
            or assessor_pred.ndim != 3
            or assessor_pred.shape[1] < 5
        ):
            raise RuntimeError("Assessor decoded tensor mismatch.")

        assessor_cls = assessor_pred[:, 4:, :]
        anchor_confidence = assessor_cls.max(dim=1).values

        if anchor_confidence.shape[1] < TOPK_R:
            raise RuntimeError(
                "Assessor has fewer anchors than TOPK_R."
            )

        reliability = float(
            torch.topk(
                anchor_confidence,
                k=TOPK_R,
                dim=1,
                largest=True,
                sorted=True,
            ).values.mean().item()
        )

    accepted = reliability >= TAU_R
    return reliability, bool(accepted)


def build_observation_memory(
    frame_tracking,
    filtered,
    i_d043: np.ndarray,
    teacher_scores: torch.Tensor,
) -> dict:
    memory = {}

    for class_id in PRIMARY_CLASS_IDS:
        class_result = frame_tracking.per_class[class_id]

        track_ids = class_result.output_track_ids
        detection_indices = class_result.output_detection_indices

        if len(track_ids) != len(detection_indices):
            raise RuntimeError(
                f"Track/detection-index length mismatch for class {class_id}."
            )

        if len(np.unique(track_ids)) != len(track_ids):
            raise RuntimeError(
                f"Duplicate emitted track ID within class {class_id}."
            )

        class_mask = filtered.classes == float(class_id)
        i_c = i_d043[class_mask]

        if len(i_c) != class_result.input_detection_count:
            raise RuntimeError(
                f"Class-specific provenance/input count mismatch for class {class_id}."
            )

        for track_id, detection_index in zip(
            track_ids,
            detection_indices,
        ):
            j = int(detection_index)

            if j < 0 or j >= len(i_c):
                raise RuntimeError(
                    f"ByteTrack detection index out of bounds: "
                    f"class={class_id}, j={j}, input_count={len(i_c)}"
                )

            raw_anchor = int(i_c[j])

            if raw_anchor < 0 or raw_anchor >= 5040:
                raise RuntimeError(
                    f"Raw anchor out of bounds: {raw_anchor}"
                )

            key = (int(class_id), int(track_id))

            if key in memory:
                raise RuntimeError(
                    f"Duplicate temporal-memory key: {key}"
                )

            q = (
                torch.sigmoid(
                    teacher_scores[0, :, raw_anchor]
                )
                .detach()
                .clone()
            )

            if q.shape != (4,):
                raise RuntimeError(
                    f"Unexpected memory-target shape for {key}: {tuple(q.shape)}"
                )

            if q.requires_grad or q.grad_fn is not None:
                raise RuntimeError(
                    f"Temporal target was not detached for {key}."
                )

            if not torch.isfinite(q).all():
                raise RuntimeError(
                    f"Non-finite temporal target for {key}."
                )

            memory[key] = {
                "q": q,
                "raw_anchor": raw_anchor,
                "class_detection_index": j,
            }

    return memory


def bernoulli_js_from_student_logits(
    student_logits: torch.Tensor,
    teacher_probabilities: torch.Tensor,
) -> torch.Tensor:
    if student_logits.shape != teacher_probabilities.shape:
        raise RuntimeError("Temporal JS tensor shape mismatch.")

    if teacher_probabilities.requires_grad:
        raise RuntimeError("Temporal teacher targets must be detached.")

    if not torch.isfinite(student_logits).all():
        raise RuntimeError("Non-finite temporal student logits.")

    if not torch.isfinite(teacher_probabilities).all():
        raise RuntimeError("Non-finite temporal teacher probabilities.")

    if (
        torch.any(teacher_probabilities < 0.0)
        or torch.any(teacher_probabilities > 1.0)
    ):
        raise RuntimeError(
            "Temporal teacher probabilities outside [0, 1]."
        )

    p = torch.sigmoid(student_logits)
    log_p = F.logsigmoid(student_logits)
    log_1mp = F.logsigmoid(-student_logits)

    log_q = torch.log(teacher_probabilities)
    log_1mq = torch.log1p(-teacher_probabilities)
    log_two = math.log(2.0)

    log_m = torch.logaddexp(log_p, log_q) - log_two
    log_1mm = torch.logaddexp(log_1mp, log_1mq) - log_two

    kl_q_m = (
        torch.xlogy(teacher_probabilities, teacher_probabilities)
        - teacher_probabilities * log_m
        + torch.xlogy(
            1.0 - teacher_probabilities,
            1.0 - teacher_probabilities,
        )
        - (1.0 - teacher_probabilities) * log_1mm
    )

    kl_p_m = (
        p * (log_p - log_m)
        + (1.0 - p) * (log_1mp - log_1mm)
    )

    js = 0.5 * (kl_q_m + kl_p_m)

    if not torch.isfinite(js).all():
        raise RuntimeError(
            "Non-finite temporal Bernoulli-JS value."
        )

    return js

def initialize_adaptation_state():
    """
    Create D048/D049 sequence-local adaptive state from frozen EXP-001.

    Returns independent frozen assessor, EMA teacher, adaptive student,
    exact Adam optimizer, wrappers, and initial structural metadata.
    """

    (
        assessor_wrapper,
        assessor,
        assessor_structure,
    ) = load_unfused_source_model(
        CHECKPOINT,
        device="cuda:0",
    )

    (
        teacher_wrapper,
        teacher,
        teacher_structure,
    ) = load_unfused_source_model(
        CHECKPOINT,
        device="cuda:0",
    )

    (
        student_wrapper,
        student,
        student_structure,
    ) = load_unfused_source_model(
        CHECKPOINT,
        device="cuda:0",
    )

    assessor.eval()
    teacher.eval()
    student.eval()

    for parameter in assessor.parameters():
        parameter.requires_grad_(False)

    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    for name, parameter in student.named_parameters():
        parameter.requires_grad_(
            name.startswith(
                TRAINABLE_PREFIX
            )
        )

    trainable = [
        (
            name,
            parameter,
        )
        for name, parameter
        in student.named_parameters()
        if parameter.requires_grad
    ]

    trainable_tensor_count = len(
        trainable
    )

    trainable_parameter_count = sum(
        parameter.numel()
        for _, parameter
        in trainable
    )

    if (
        trainable_tensor_count
        != EXPECTED_TRAINABLE_TENSORS
    ):
        raise RuntimeError(
            "Adaptive student trainable tensor "
            f"count mismatch: {trainable_tensor_count}"
        )

    if (
        trainable_parameter_count
        != EXPECTED_TRAINABLE_PARAMS
    ):
        raise RuntimeError(
            "Adaptive student trainable parameter "
            f"count mismatch: {trainable_parameter_count}"
        )

    for model_label, model in (
        ("assessor", assessor),
        ("teacher", teacher),
        ("student", student),
    ):
        training_bn = [
            name
            for name, module
            in model.named_modules()
            if (
                isinstance(
                    module,
                    torch.nn.BatchNorm2d,
                )
                and module.training
            )
        ]

        if training_bn:
            raise RuntimeError(
                f"{model_label}: BatchNorm unexpectedly "
                f"in training mode: {training_bn[:5]}"
            )

    for wrapper_label, wrapper in (
        ("assessor", assessor_wrapper),
        ("teacher", teacher_wrapper),
        ("student", student_wrapper),
    ):
        if wrapper.predictor is not None:
            raise RuntimeError(
                f"{wrapper_label}: predictor unexpectedly "
                "created during adaptive initialization."
            )

    for structure_label, structure in (
        ("assessor", assessor_structure),
        ("teacher", teacher_structure),
        ("student", student_structure),
    ):
        if (
            structure[
                "batchnorm2d_count"
            ]
            != 81
        ):
            raise RuntimeError(
                f"{structure_label}: BN count mismatch."
            )

        if (
            structure[
                "cv3_parameter_tensor_count"
            ]
            != 42
        ):
            raise RuntimeError(
                f"{structure_label}: cv3 tensor count mismatch."
            )

    optimizer = torch.optim.Adam(
        [
            parameter
            for _, parameter
            in trainable
        ],
        lr=ADAM_LR,
        betas=ADAM_BETAS,
        eps=ADAM_EPS,
        weight_decay=ADAM_WEIGHT_DECAY,
        amsgrad=False,
        maximize=False,
        foreach=False,
        capturable=False,
        differentiable=False,
        fused=False,
    )

    return {
        "assessor_wrapper":
            assessor_wrapper,

        "assessor":
            assessor,

        "teacher_wrapper":
            teacher_wrapper,

        "teacher":
            teacher,

        "student_wrapper":
            student_wrapper,

        "student":
            student,

        "optimizer":
            optimizer,

        "assessor_structure":
            assessor_structure,

        "teacher_structure":
            teacher_structure,

        "student_structure":
            student_structure,

        "trainable_tensor_count":
            trainable_tensor_count,

        "trainable_parameter_count":
            trainable_parameter_count,
    }



def adapt_current_frame(
    image_bgr,
    sequence_local_ordinal: int,
    assessor,
    teacher,
    student,
    optimizer,
    frame_tracking,
    filtered,
    i_d043,
    previous_memory: dict,
) -> dict:
    """
    Apply the frozen D055 M3 causal update for frame t.

    Causal lifecycle:
      predict_t -> D043 -> ByteTrack_t -> reliability_t ->
      pre-update EMA observation_t -> M2 update_t with temporal loss when available ->
      EMA parameter update_t -> memory_t -> t+1.

    Reliability is diagnostic only; all frames receive parameter updates. Observation memory is refreshed
    on every chronological frame, regardless of reliability. No same-frame
    replacement prediction is produced.
    """

    if image_bgr is None:
        raise RuntimeError("M3 adaptation received an empty image.")

    reliability, accepted = compute_frozen_reliability(
        assessor,
        image_bgr,
    )

    # D055: current observation must use the pre-update EMA teacher.
    current_teacher_scores = teacher_raw_scores(
        teacher,
        image_bgr,
    )

    current_memory = build_observation_memory(
        frame_tracking,
        filtered,
        i_d043,
        current_teacher_scores,
    )

    common_keys = sorted(
        set(previous_memory.keys())
        & set(current_memory.keys())
    )

    strict_t1_pair_count = len(common_keys)

    result = {
        "reliability":
            float(reliability),

        "accepted":
            bool(accepted),

        "optimizer_step":
            False,

        "ema_update":
            False,

        "loss":
            None,

        "m2_loss":
            None,

        "temporal_loss":
            None,

        "student_factor":
            None,

        "current_memory":
            current_memory,

        "current_memory_count":
            len(current_memory),

        "strict_t1_pair_count":
            strict_t1_pair_count,

        "temporal_objective_active":
            False,

        "projection_applied":
            False,

        "norm_bound_applied":
            False,

        "m2_gradient_norm":
            None,

        "temporal_gradient_norm":
            None,

        "pre_projection_dot":
            None,

        "post_projection_dot":
            None,

        "projected_temporal_norm":
            None,

        "auxiliary_gradient_norm":
            None,

        "auxiliary_dot_m2":
            None,

        "final_gradient_norm":
            None,

        "m2_nonzero_gradient_tensor_count":
            0,

        "temporal_nonzero_gradient_tensor_count":
            0,

        "m2_nonzero_coordinate_count":
            0,

        "temporal_nonzero_coordinate_count":
            0,

        "nonzero_gradient_tensor_count":
            0,

        "forbidden_gradient_tensor_count":
            0,
    }

    # EXP-038: No-reliability-gate ablation.
    # Preserve reliability measurements for comparison with EXP-037.
    # All frames proceed to adaptation regardless of gate acceptance.

    x_clean = preprocess_bgr_unfused(
        image_bgr,
        student,
        device="cuda:0",
    )

    student_factor = (
        EVEN_FACTOR
        if sequence_local_ordinal % 2 == 0
        else ODD_FACTOR
    )

    x_student = torch.clamp(
        x_clean * student_factor,
        min=0.0,
        max=1.0,
    )

    # Preserve the exact M2 teacher target basis, now reusing the already
    # computed pre-update EMA teacher raw scores for this frame.
    with torch.no_grad():
        teacher_probabilities = torch.sigmoid(
            current_teacher_scores
        )

        teacher_anchor_confidence = (
            teacher_probabilities
            .max(dim=1)
            .values[0]
        )

        if teacher_anchor_confidence.numel() < TOPK_T:
            raise RuntimeError(
                "Teacher has fewer anchors than TOPK_T."
            )

        _, teacher_indices = torch.topk(
            teacher_anchor_confidence,
            k=TOPK_T,
            largest=True,
            sorted=True,
        )

        q = (
            teacher_probabilities[
                0,
                :,
                teacher_indices
            ]
            .detach()
            .clone()
        )

        p_entropy = torch.clamp(
            q,
            min=ENTROPY_EPS,
            max=1.0 - ENTROPY_EPS,
        )

        entropy = -(
            p_entropy * torch.log(p_entropy)
            + (1.0 - p_entropy)
            * torch.log(1.0 - p_entropy)
        ) / math.log(2.0)

        anchor_uncertainty = entropy.mean(dim=0)
        anchor_weight = 1.0 - anchor_uncertainty

    optimizer.zero_grad(set_to_none=True)

    student_out = student(x_student)

    if (
        not isinstance(student_out, tuple)
        or len(student_out) < 2
        or not isinstance(student_out[1], dict)
        or "scores" not in student_out[1]
    ):
        raise RuntimeError(
            "Student raw score interface mismatch."
        )

    student_logits_all = student_out[1]["scores"]

    if (
        not torch.is_tensor(student_logits_all)
        or student_logits_all.ndim != 3
        or student_logits_all.shape[0] != 1
        or student_logits_all.shape[1] != 4
    ):
        raise RuntimeError(
            "Student score tensor mismatch."
        )

    if not student_logits_all.requires_grad:
        raise RuntimeError(
            "Student score tensor does not require gradient."
        )

    student_logits = student_logits_all[
        0,
        :,
        teacher_indices
    ]

    per_class_bce = F.binary_cross_entropy_with_logits(
        student_logits,
        q,
        reduction="none",
    )

    per_anchor_bce = per_class_bce.mean(dim=0)

    m2_loss = (
        (anchor_weight * per_anchor_bce).sum()
        / (anchor_weight.sum() + LOSS_EPS)
    )

    if not torch.isfinite(m2_loss).item():
        raise RuntimeError(
            "Non-finite M2 adaptation loss."
        )

    trainable = [
        (name, parameter)
        for name, parameter in student.named_parameters()
        if parameter.requires_grad
    ]

    if len(trainable) != EXPECTED_TRAINABLE_TENSORS:
        raise RuntimeError(
            "M3 native trainable tensor-count mismatch."
        )

    trainable_parameters = [
        parameter
        for _, parameter in trainable
    ]

    if (
        sum(parameter.numel() for parameter in trainable_parameters)
        != EXPECTED_TRAINABLE_PARAMS
    ):
        raise RuntimeError(
            "M3 native trainable coordinate-count mismatch."
        )

    temporal_loss = None

    if strict_t1_pair_count > 0:
        current_raw_anchors = [
            int(current_memory[key]["raw_anchor"])
            for key in common_keys
        ]

        temporal_student_logits = torch.stack(
            [
                student_logits_all[
                    0,
                    :,
                    raw_anchor
                ]
                for raw_anchor in current_raw_anchors
            ],
            dim=0,
        )

        temporal_targets = torch.stack(
            [
                previous_memory[key]["q"]
                for key in common_keys
            ],
            dim=0,
        ).detach()

        if temporal_student_logits.shape != (
            strict_t1_pair_count,
            4,
        ):
            raise RuntimeError(
                "Temporal student-logit shape mismatch."
            )

        if temporal_targets.shape != (
            strict_t1_pair_count,
            4,
        ):
            raise RuntimeError(
                "Temporal target shape mismatch."
            )

        if temporal_targets.requires_grad:
            raise RuntimeError(
                "Temporal targets unexpectedly require gradient."
            )

        temporal_js = bernoulli_js_from_student_logits(
            temporal_student_logits,
            temporal_targets,
        )

        temporal_loss = temporal_js.mean()

        if not torch.isfinite(temporal_loss).item():
            raise RuntimeError(
                "Non-finite temporal JS loss."
            )

    m2_nonzero_gradient_tensor_count = 0
    temporal_nonzero_gradient_tensor_count = 0
    m2_nonzero_coordinate_count = 0
    temporal_nonzero_coordinate_count = 0

    projection_applied = False
    norm_bound_applied = False

    m2_gradient_norm = None
    temporal_gradient_norm = None
    pre_projection_dot = None
    post_projection_dot = None
    projected_temporal_norm = None
    auxiliary_gradient_norm = None
    auxiliary_dot_m2 = None
    final_gradient_norm = None

    if temporal_loss is None:
        # No strict t-1 pair: preserve the exact M2 optimization path.
        m2_loss.backward()

        for _, parameter in trainable:
            gradient = parameter.grad

            if gradient is None:
                continue

            if not torch.isfinite(gradient).all():
                raise RuntimeError(
                    "Non-finite M2 gradient detected."
                )

            if torch.any(gradient != 0).item():
                m2_nonzero_gradient_tensor_count += 1
                m2_nonzero_coordinate_count += int(
                    torch.count_nonzero(
                        gradient
                    ).item()
                )

    else:
        # D055 / frozen M3-C: compute M2 and temporal gradients separately
        # in the single global native-order cv3 gradient space.
        m2_gradients = torch.autograd.grad(
            m2_loss,
            trainable_parameters,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )

        temporal_gradients = torch.autograd.grad(
            temporal_loss,
            trainable_parameters,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )

        if len(m2_gradients) != len(trainable_parameters):
            raise RuntimeError(
                "M2 gradient tuple length mismatch."
            )

        if len(temporal_gradients) != len(
            trainable_parameters
        ):
            raise RuntimeError(
                "Temporal gradient tuple length mismatch."
            )

        m2_flat_parts = []
        temporal_flat_parts = []

        for (
            parameter,
            m2_gradient,
            temporal_gradient,
        ) in zip(
            trainable_parameters,
            m2_gradients,
            temporal_gradients,
        ):
            if m2_gradient is not None:
                if m2_gradient.shape != parameter.shape:
                    raise RuntimeError(
                        "M2 gradient shape mismatch."
                    )

                if not torch.isfinite(
                    m2_gradient
                ).all():
                    raise RuntimeError(
                        "Non-finite M2 gradient detected."
                    )

                if torch.any(
                    m2_gradient != 0
                ).item():
                    m2_nonzero_gradient_tensor_count += 1
                    m2_nonzero_coordinate_count += int(
                        torch.count_nonzero(
                            m2_gradient
                        ).item()
                    )

                m2_flat_parts.append(
                    m2_gradient.detach().reshape(-1)
                )
            else:
                m2_flat_parts.append(
                    torch.zeros(
                        parameter.numel(),
                        device=parameter.device,
                        dtype=parameter.dtype,
                    )
                )

            if temporal_gradient is not None:
                if temporal_gradient.shape != parameter.shape:
                    raise RuntimeError(
                        "Temporal gradient shape mismatch."
                    )

                if not torch.isfinite(
                    temporal_gradient
                ).all():
                    raise RuntimeError(
                        "Non-finite temporal gradient detected."
                    )

                if torch.any(
                    temporal_gradient != 0
                ).item():
                    temporal_nonzero_gradient_tensor_count += 1
                    temporal_nonzero_coordinate_count += int(
                        torch.count_nonzero(
                            temporal_gradient
                        ).item()
                    )

                temporal_flat_parts.append(
                    temporal_gradient.detach().reshape(-1)
                )
            else:
                temporal_flat_parts.append(
                    torch.zeros(
                        parameter.numel(),
                        device=parameter.device,
                        dtype=parameter.dtype,
                    )
                )

        m2_flat = torch.cat(m2_flat_parts)
        temporal_flat = torch.cat(
            temporal_flat_parts
        )

        if m2_flat.numel() != EXPECTED_TRAINABLE_PARAMS:
            raise RuntimeError(
                "Flattened M2 gradient coordinate count mismatch."
            )

        if (
            temporal_flat.numel()
            != EXPECTED_TRAINABLE_PARAMS
        ):
            raise RuntimeError(
                "Flattened temporal gradient coordinate count mismatch."
            )

        m2_norm_tensor = torch.linalg.vector_norm(
            m2_flat
        )
        temporal_norm_tensor = torch.linalg.vector_norm(
            temporal_flat
        )

        if (
            not torch.isfinite(m2_norm_tensor)
            or not torch.isfinite(
                temporal_norm_tensor
            )
        ):
            raise RuntimeError(
                "Non-finite M3 input gradient norm."
            )

        pre_dot_tensor = torch.dot(
            m2_flat,
            temporal_flat,
        )

        if not torch.isfinite(pre_dot_tensor):
            raise RuntimeError(
                "Non-finite M3 pre-projection dot product."
            )

        m2_norm_sq_tensor = torch.dot(
            m2_flat,
            m2_flat,
        )

        if not torch.isfinite(m2_norm_sq_tensor):
            raise RuntimeError(
                "Non-finite M3 M2 squared norm."
            )

        pre_projection_dot = float(
            pre_dot_tensor.item()
        )

        conflict_detected = (
            pre_projection_dot < 0.0
        )

        if float(m2_norm_sq_tensor.item()) == 0.0:
            projection_applied = False
            projected_temporal = torch.zeros_like(
                temporal_flat
            )
        elif conflict_detected:
            projection_applied = True
            projected_temporal = (
                temporal_flat
                - (
                    pre_dot_tensor
                    / m2_norm_sq_tensor
                )
                * m2_flat
            )
        else:
            projection_applied = False
            projected_temporal = temporal_flat.clone()

        if not torch.isfinite(
            projected_temporal
        ).all():
            raise RuntimeError(
                "Non-finite projected temporal gradient."
            )

        post_dot_tensor = torch.dot(
            m2_flat,
            projected_temporal,
        )

        projected_temporal_norm_tensor = (
            torch.linalg.vector_norm(
                projected_temporal
            )
        )

        if (
            not torch.isfinite(post_dot_tensor)
            or not torch.isfinite(
                projected_temporal_norm_tensor
            )
        ):
            raise RuntimeError(
                "Non-finite projected-gradient statistic."
            )

        post_projection_dot = float(
            post_dot_tensor.item()
        )
        projected_temporal_norm = float(
            projected_temporal_norm_tensor.item()
        )

        if projected_temporal_norm == 0.0:
            norm_bound_applied = False
            auxiliary = torch.zeros_like(
                projected_temporal
            )
        elif (
            projected_temporal_norm
            > float(m2_norm_tensor.item())
        ):
            norm_bound_applied = True
            auxiliary = (
                projected_temporal
                * (
                    m2_norm_tensor
                    / projected_temporal_norm_tensor
                )
            )
        else:
            norm_bound_applied = False
            auxiliary = projected_temporal.clone()

        if not torch.isfinite(auxiliary).all():
            raise RuntimeError(
                "Non-finite M3 auxiliary gradient."
            )

        auxiliary_norm_tensor = (
            torch.linalg.vector_norm(
                auxiliary
            )
        )
        auxiliary_dot_m2_tensor = torch.dot(
            m2_flat,
            auxiliary,
        )
        final_gradient = m2_flat + auxiliary
        final_gradient_norm_tensor = (
            torch.linalg.vector_norm(
                final_gradient
            )
        )

        if (
            not torch.isfinite(
                auxiliary_norm_tensor
            )
            or not torch.isfinite(
                auxiliary_dot_m2_tensor
            )
            or not torch.isfinite(
                final_gradient_norm_tensor
            )
            or not torch.isfinite(
                final_gradient
            ).all()
        ):
            raise RuntimeError(
                "Non-finite M3 final gradient statistic."
            )

        m2_gradient_norm = float(
            m2_norm_tensor.item()
        )
        temporal_gradient_norm = float(
            temporal_norm_tensor.item()
        )
        auxiliary_gradient_norm = float(
            auxiliary_norm_tensor.item()
        )
        auxiliary_dot_m2 = float(
            auxiliary_dot_m2_tensor.item()
        )
        final_gradient_norm = float(
            final_gradient_norm_tensor.item()
        )

        reconstructed_gradients = []
        reconstructed_parts = []
        offset = 0

        for parameter in trainable_parameters:
            next_offset = (
                offset + parameter.numel()
            )

            parameter_gradient = (
                final_gradient[
                    offset:next_offset
                ].reshape_as(parameter)
            )

            if (
                parameter_gradient.shape
                != parameter.shape
            ):
                raise RuntimeError(
                    "M3 reconstructed gradient shape mismatch."
                )

            if not torch.isfinite(
                parameter_gradient
            ).all():
                raise RuntimeError(
                    "Non-finite reconstructed M3 gradient."
                )

            reconstructed_gradients.append(
                parameter_gradient
            )
            reconstructed_parts.append(
                parameter_gradient.reshape(-1)
            )
            offset = next_offset

        if offset != EXPECTED_TRAINABLE_PARAMS:
            raise RuntimeError(
                "M3 reconstructed coordinate count mismatch."
            )

        reconstructed_flat = torch.cat(
            reconstructed_parts
        )

        if not torch.equal(
            reconstructed_flat,
            final_gradient,
        ):
            raise RuntimeError(
                "M3 global-to-parameter reconstruction failed."
            )

        # Verification tolerances only; they are not method
        # hyperparameters and never modify the gradient.
        dtype_eps = torch.finfo(m2_flat.dtype).eps

        dot_tolerance = float(
            (
                64.0
                * dtype_eps
                * torch.maximum(
                    m2_norm_tensor
                    * torch.linalg.vector_norm(
                        auxiliary
                    ),
                    torch.ones(
                        (),
                        device=m2_flat.device,
                        dtype=m2_flat.dtype,
                    ),
                )
            ).item()
        )

        norm_tolerance = float(
            (
                64.0
                * dtype_eps
                * torch.maximum(
                    m2_norm_tensor,
                    torch.ones(
                        (),
                        device=m2_flat.device,
                        dtype=m2_flat.dtype,
                    ),
                )
            ).item()
        )

        if auxiliary_dot_m2 < -dot_tolerance:
            raise RuntimeError(
                "M3 conflict-removal invariant failed."
            )

        if (
            auxiliary_gradient_norm
            > float(m2_norm_tensor.item())
            + norm_tolerance
        ):
            raise RuntimeError(
                "M3 auxiliary norm-bound invariant failed."
            )

        if not all(
            parameter.grad is None
            for parameter in trainable_parameters
        ):
            raise RuntimeError(
                "autograd.grad unexpectedly populated parameter.grad."
            )

        # Production bridge: assign the audited reconstructed global
        # gradient to the exact native trainable parameter objects that
        # the frozen Adam optimizer owns.
        for parameter, gradient in zip(
            trainable_parameters,
            reconstructed_gradients,
        ):
            parameter.grad = gradient.detach().clone()

    nonzero_gradient_names = []
    forbidden_gradient_names = []

    for name, parameter in student.named_parameters():
        if parameter.grad is None:
            continue

        if not torch.isfinite(
            parameter.grad
        ).all():
            raise RuntimeError(
                f"Non-finite parameter gradient: {name}"
            )

        if torch.any(
            parameter.grad != 0
        ).item():
            if name.startswith(
                TRAINABLE_PREFIX
            ):
                nonzero_gradient_names.append(
                    name
                )
            else:
                forbidden_gradient_names.append(
                    name
                )

    if len(nonzero_gradient_names) == 0:
        raise RuntimeError(
            "Frame produced no useful cv3 gradient."
        )

    if forbidden_gradient_names:
        raise RuntimeError(
            "Forbidden gradient detected outside cv3: "
            f"{forbidden_gradient_names[:5]}"
        )

    optimizer.step()

    with torch.no_grad():
        teacher_parameters = dict(
            teacher.named_parameters()
        )

        student_parameters = dict(
            student.named_parameters()
        )

        if (
            teacher_parameters.keys()
            != student_parameters.keys()
        ):
            raise RuntimeError(
                "Teacher/student parameter-name mismatch."
            )

        for name in teacher_parameters:
            teacher_parameters[name].lerp_(
                student_parameters[name],
                1.0 - EMA_ALPHA,
            )

    result.update(
        {
            "optimizer_step":
                True,

            "ema_update":
                True,

            # Keep inherited key semantics for M2 accounting.
            "loss":
                float(
                    m2_loss.detach().item()
                ),

            "m2_loss":
                float(
                    m2_loss.detach().item()
                ),

            "temporal_loss":
                (
                    float(
                        temporal_loss.detach().item()
                    )
                    if temporal_loss is not None
                    else None
                ),

            "student_factor":
                float(student_factor),

            "temporal_objective_active":
                temporal_loss is not None,

            "projection_applied":
                bool(projection_applied),

            "norm_bound_applied":
                bool(norm_bound_applied),

            "m2_gradient_norm":
                m2_gradient_norm,

            "temporal_gradient_norm":
                temporal_gradient_norm,

            "pre_projection_dot":
                pre_projection_dot,

            "post_projection_dot":
                post_projection_dot,

            "projected_temporal_norm":
                projected_temporal_norm,

            "auxiliary_gradient_norm":
                auxiliary_gradient_norm,

            "auxiliary_dot_m2":
                auxiliary_dot_m2,

            "final_gradient_norm":
                final_gradient_norm,

            "m2_nonzero_gradient_tensor_count":
                m2_nonzero_gradient_tensor_count,

            "temporal_nonzero_gradient_tensor_count":
                temporal_nonzero_gradient_tensor_count,

            "m2_nonzero_coordinate_count":
                m2_nonzero_coordinate_count,

            "temporal_nonzero_coordinate_count":
                temporal_nonzero_coordinate_count,

            "nonzero_gradient_tensor_count":
                len(nonzero_gradient_names),

            "forbidden_gradient_tensor_count":
                len(forbidden_gradient_names),
        }
    )

    return result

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

    adaptation_state = (
        initialize_adaptation_state()
    )

    assessor_wrapper = (
        adaptation_state[
            "assessor_wrapper"
        ]
    )

    assessor = (
        adaptation_state[
            "assessor"
        ]
    )

    teacher_wrapper = (
        adaptation_state[
            "teacher_wrapper"
        ]
    )

    teacher = (
        adaptation_state[
            "teacher"
        ]
    )

    student_wrapper = (
        adaptation_state[
            "student_wrapper"
        ]
    )

    student = (
        adaptation_state[
            "student"
        ]
    )

    optimizer = (
        adaptation_state[
            "optimizer"
        ]
    )

    structure_before = (
        adaptation_state[
            "student_structure"
        ]
    )

    # Preserve the validated EXP-036C scoring path:
    # frame-t prediction is always produced by the
    # current pre-update student.
    wrapper = student_wrapper
    model = student

    model_load_seconds = (
        time.perf_counter()
        - load_start
    )

    for wrapper_label, state_wrapper in (
        ("assessor", assessor_wrapper),
        ("teacher", teacher_wrapper),
        ("student", student_wrapper),
    ):
        if state_wrapper.predictor is not None:
            raise RuntimeError(
                f"{wrapper_label}: predictor unexpectedly "
                "created during sequence reset."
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

    reliability_evaluated_frames = 0
    reliability_accepted_frames = 0
    reliability_rejected_frames = 0

    optimizer_steps = 0
    ema_updates = 0

    reliability_sum = 0.0
    reliability_min = None
    reliability_max = None

    adaptation_loss_sum = 0.0
    adaptation_loss_count = 0

    max_nonzero_gradient_tensors = 0
    forbidden_gradient_tensors_total = 0

    # D055 strict temporal state is sequence-local and must never cross
    # a UA-DETRAC sequence boundary.
    previous_memory = {}

    temporal_memory_refresh_frames = 0
    strict_t1_pair_frames = 0
    strict_t1_pair_objects_total = 0

    temporal_active_updates = 0
    temporal_loss_sum = 0.0
    temporal_loss_count = 0

    projection_applied_updates = 0
    norm_bound_applied_updates = 0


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
            predict_primary_frame_with_provenance(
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

        valid_mask = np.asarray(
            filtered.valid_mask,
            dtype=bool,
        )

        if valid_mask.ndim != 1:
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "D043 valid_mask must be one-dimensional."
            )

        if len(valid_mask) != len(
            prediction["i_primary"]
        ):
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "D043/provenance input length mismatch."
            )

        i_d043 = np.asarray(
            prediction["i_primary"][valid_mask],
            dtype=np.int64,
        )

        if len(i_d043) != len(filtered.boxes):
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "D043/provenance output length mismatch."
            )

        if len(i_d043) != int(
            filtered.positive_area_prediction_count
        ):
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "D043 positive-area/provenance accounting mismatch."
            )

        if i_d043.ndim != 1:
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "D043 provenance vector must be one-dimensional."
            )

        if len(i_d043) > 0 and (
            np.any(i_d043 < 0)
            or np.any(i_d043 >= 5040)
        ):
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "D043 raw-anchor provenance out of bounds."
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


        # D055 causal order:
        # frame-t prediction, D043 filtering, and ByteTrack consumption
        # are complete before reliability/adaptation. The pre-update EMA
        # teacher observation is then formed for strict t-1 memory.
        adaptation_result = (
            adapt_current_frame(
                image_bgr=prediction[
                    "image_bgr"
                ],
                sequence_local_ordinal=(
                    index - 1
                ),
                assessor=assessor,
                teacher=teacher,
                student=student,
                optimizer=optimizer,
                frame_tracking=frame_tracking,
                filtered=filtered,
                i_d043=i_d043,
                previous_memory=previous_memory,
            )
        )

        # D055 memory replacement occurs on every chronological frame,
        # including reliability-rejected frames.
        previous_memory = adaptation_result[
            "current_memory"
        ]

        temporal_memory_refresh_frames += 1

        strict_t1_pair_count = int(
            adaptation_result[
                "strict_t1_pair_count"
            ]
        )

        if strict_t1_pair_count < 0:
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "negative strict t-1 pair count."
            )

        if strict_t1_pair_count > 0:
            strict_t1_pair_frames += 1
            strict_t1_pair_objects_total += (
                strict_t1_pair_count
            )

        reliability = float(
            adaptation_result[
                "reliability"
            ]
        )

        reliability_evaluated_frames += 1
        reliability_sum += reliability

        reliability_min = (
            reliability
            if reliability_min is None
            else min(
                reliability_min,
                reliability,
            )
        )

        reliability_max = (
            reliability
            if reliability_max is None
            else max(
                reliability_max,
                reliability,
            )
        )

        if adaptation_result[
            "accepted"
        ]:
            reliability_accepted_frames += 1
        else:
            reliability_rejected_frames += 1

        if adaptation_result[
            "optimizer_step"
        ]:
            optimizer_steps += 1

        if adaptation_result[
            "ema_update"
        ]:
            ema_updates += 1

        if adaptation_result[
            "loss"
        ] is not None:
            adaptation_loss_sum += float(
                adaptation_result[
                    "loss"
                ]
            )
            adaptation_loss_count += 1

        temporal_active = bool(
            adaptation_result[
                "temporal_objective_active"
            ]
        )

        temporal_loss = adaptation_result[
            "temporal_loss"
        ]

        if temporal_active:
            if strict_t1_pair_count <= 0:
                raise RuntimeError(
                    f"{sequence_name} frame {frame_num}: "
                    "temporal objective active without strict t-1 pair."
                )

            if temporal_loss is None:
                raise RuntimeError(
                    f"{sequence_name} frame {frame_num}: "
                    "active temporal objective missing temporal loss."
                )

            temporal_active_updates += 1
            temporal_loss_sum += float(
                temporal_loss
            )
            temporal_loss_count += 1
        else:
            if temporal_loss is not None:
                raise RuntimeError(
                    f"{sequence_name} frame {frame_num}: "
                    "inactive temporal objective has temporal loss."
                )

        if adaptation_result[
            "projection_applied"
        ]:
            if not temporal_active:
                raise RuntimeError(
                    f"{sequence_name} frame {frame_num}: "
                    "projection applied without temporal objective."
                )
            projection_applied_updates += 1

        if adaptation_result[
            "norm_bound_applied"
        ]:
            if not temporal_active:
                raise RuntimeError(
                    f"{sequence_name} frame {frame_num}: "
                    "norm bound applied without temporal objective."
                )
            norm_bound_applied_updates += 1

        max_nonzero_gradient_tensors = max(
            max_nonzero_gradient_tensors,
            int(
                adaptation_result[
                    "nonzero_gradient_tensor_count"
                ]
            ),
        )

        forbidden_gradient_tensors_total += int(
            adaptation_result[
                "forbidden_gradient_tensor_count"
            ]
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
        reliability_evaluated_frames
        != len(
            images
        )
    ):
        raise RuntimeError(
            f"{sequence_name}: reliability frame-count mismatch."
        )

    if (
        reliability_accepted_frames
        + reliability_rejected_frames
        != reliability_evaluated_frames
    ):
        raise RuntimeError(
            f"{sequence_name}: reliability gate accounting mismatch."
        )

    if (
        optimizer_steps
        != reliability_evaluated_frames
        or ema_updates
        != reliability_evaluated_frames
        or adaptation_loss_count
        != reliability_evaluated_frames
    ):
        raise RuntimeError(
            f"{sequence_name}: all-frame/update accounting mismatch."
        )

    if (
        forbidden_gradient_tensors_total
        != 0
    ):
        raise RuntimeError(
            f"{sequence_name}: forbidden adaptive gradient detected."
        )

    if (
        temporal_memory_refresh_frames
        != len(images)
    ):
        raise RuntimeError(
            f"{sequence_name}: temporal memory refresh mismatch."
        )

    if temporal_loss_count != temporal_active_updates:
        raise RuntimeError(
            f"{sequence_name}: temporal loss/update accounting mismatch."
        )

    if (
        temporal_active_updates
        > optimizer_steps
    ):
        raise RuntimeError(
            f"{sequence_name}: temporal updates exceed optimizer steps."
        )

    if (
        projection_applied_updates
        > temporal_active_updates
        or norm_bound_applied_updates
        > temporal_active_updates
    ):
        raise RuntimeError(
            f"{sequence_name}: M3 gradient-rule accounting mismatch."
        )

    if (
        strict_t1_pair_frames
        > temporal_memory_refresh_frames
    ):
        raise RuntimeError(
            f"{sequence_name}: strict t-1 pair-frame accounting mismatch."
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

        "adaptation": {
            "enabled":
                True,

            "causal_order":
                (
                    "predict_t -> D043/filter -> ByteTrack_t -> "
                    "reliability_t -> "
                    "EMA_teacher_observation_preupdate_t -> "
                    "optional_M2+temporal_update_t -> "
                    "optional_EMA_parameter_update_t -> "
                    "memory_t -> t+1"
                ),

            "same_frame_reprediction":
                False,

            "sequence_local_reset":
                True,

            "temporal_memory_semantics":
                (
                    "STRICT_T_MINUS_1_REPLACE_EVERY_FRAME_"
                    "INCLUDING_REJECTED"
                ),

            "temporal_key":
                "(primary_class_id, track_id)",

            "temporal_target":
                "DETACHED_PREUPDATE_EMA_TEACHER",

            "temporal_student_view":
                "SAME_M2_PHOTOMETRIC_STUDENT_FORWARD",

            "temporal_objective":
                "BERNOULLI_JS_ALL_4_SOURCE_SCORE_CHANNELS",

            "gradient_combination":
                (
                    "GLOBAL_M2_ANCHORED_CONFLICT_PROJECTION_"
                    "WITH_NORM_BOUNDING"
                ),

            "gradient_space_parameter_count":
                EXPECTED_TRAINABLE_PARAMS,

            "tau_R":
                TAU_R,

            "topk_reliability":
                TOPK_R,

            "topk_teacher":
                TOPK_T,

            "reliability_evaluated_frames":
                reliability_evaluated_frames,

            "accepted_frames":
                reliability_accepted_frames,

            "rejected_frames":
                reliability_rejected_frames,

            "acceptance_fraction":
                (
                    reliability_accepted_frames
                    / reliability_evaluated_frames
                    if reliability_evaluated_frames > 0
                    else None
                ),

            "optimizer_steps":
                optimizer_steps,

            "ema_updates":
                ema_updates,

            "reliability_mean":
                (
                    reliability_sum
                    / reliability_evaluated_frames
                    if reliability_evaluated_frames > 0
                    else None
                ),

            "reliability_min":
                reliability_min,

            "reliability_max":
                reliability_max,

            "adaptation_loss_mean":
                (
                    adaptation_loss_sum
                    / adaptation_loss_count
                    if adaptation_loss_count > 0
                    else None
                ),

            "adaptation_loss_count":
                adaptation_loss_count,

            "temporal_memory_refresh_frames":
                temporal_memory_refresh_frames,

            "strict_t1_pair_frames":
                strict_t1_pair_frames,

            "strict_t1_pair_objects_total":
                strict_t1_pair_objects_total,

            "temporal_active_updates":
                temporal_active_updates,

            "updates_without_temporal_pair":
                (
                    optimizer_steps
                    - temporal_active_updates
                ),

            "temporal_loss_mean":
                (
                    temporal_loss_sum
                    / temporal_loss_count
                    if temporal_loss_count > 0
                    else None
                ),

            "temporal_loss_count":
                temporal_loss_count,

            "projection_applied_updates":
                projection_applied_updates,

            "norm_bound_applied_updates":
                norm_bound_applied_updates,

            "max_nonzero_gradient_tensor_count":
                max_nonzero_gradient_tensors,

            "forbidden_gradient_tensor_count_total":
                forbidden_gradient_tensors_total,

            "trainable_tensor_count":
                adaptation_state[
                    "trainable_tensor_count"
                ],

            "trainable_parameter_count":
                adaptation_state[
                    "trainable_parameter_count"
                ],

            "ema_alpha":
                EMA_ALPHA,

            "adam_lr":
                ADAM_LR,
        },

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

    del optimizer

    del assessor
    del teacher
    del student

    del assessor_wrapper
    del teacher_wrapper
    del student_wrapper

    del model
    del wrapper

    del adaptation_state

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


    adaptation_state = (
        initialize_adaptation_state()
    )

    structure = (
        adaptation_state[
            "student_structure"
        ]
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

    if (
        adaptation_state[
            "trainable_tensor_count"
        ]
        != EXPECTED_TRAINABLE_TENSORS
    ):
        raise RuntimeError(
            "Preflight trainable tensor mismatch."
        )

    if (
        adaptation_state[
            "trainable_parameter_count"
        ]
        != EXPECTED_TRAINABLE_PARAMS
    ):
        raise RuntimeError(
            "Preflight trainable parameter mismatch."
        )

    del adaptation_state["optimizer"]

    del adaptation_state["assessor"]
    del adaptation_state["teacher"]
    del adaptation_state["student"]

    del adaptation_state["assessor_wrapper"]
    del adaptation_state["teacher_wrapper"]
    del adaptation_state["student_wrapper"]

    del adaptation_state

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
            True,

        "optimizer_created":
            True,

        "ema_teacher_created":
            True,

        "reliability_gate_used":
            False,

        "reliability_signal":
            "raw_top25_mean",

        "tau_R":
            TAU_R,

        "topk_reliability":
            TOPK_R,

        "topk_teacher":
            TOPK_T,

        "trainable_prefix":
            TRAINABLE_PREFIX,

        "trainable_tensor_count":
            EXPECTED_TRAINABLE_TENSORS,

        "trainable_parameter_count":
            EXPECTED_TRAINABLE_PARAMS,

        "ema_alpha":
            EMA_ALPHA,

        "adam_lr":
            ADAM_LR,

        "matched_control":
            "EXP-036C_YOLO11s_UADETRAC_Train_UnfusedSourceOnly_Control",

        "sequence_state_policy":
            (
                "reset frozen assessor, adaptive student, EMA teacher, "
                "Adam optimizer, and both class-specific ByteTrack "
                "instances at each new sequence; carry adaptive state "
                "only within the current video"
            ),

        "execution_graph":
            (
                "unfused EXP-001 initialization per sequence; "
                "frame-t pre-update student prediction; "
                "manual bit-exact Ultralytics preprocessing; "
                "torchvision-backed Ultralytics NMS; "
                "D043 positive-area filter; frozen EXP-035 ByteTrack; "
                "then ungated all-frame cv3-only "
                "student update; EMA teacher update only after successful "
                "optimizer step; no same-frame re-prediction"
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
        "EXP038_PREFLIGHT=PASS"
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


    total_reliability_frames = sum(
        int(
            x[
                "adaptation"
            ][
                "reliability_evaluated_frames"
            ]
        )
        for x
        in sequence_summaries
    )

    total_accepted_frames = sum(
        int(
            x[
                "adaptation"
            ][
                "accepted_frames"
            ]
        )
        for x
        in sequence_summaries
    )

    total_rejected_frames = sum(
        int(
            x[
                "adaptation"
            ][
                "rejected_frames"
            ]
        )
        for x
        in sequence_summaries
    )

    total_optimizer_steps = sum(
        int(
            x[
                "adaptation"
            ][
                "optimizer_steps"
            ]
        )
        for x
        in sequence_summaries
    )

    total_ema_updates = sum(
        int(
            x[
                "adaptation"
            ][
                "ema_updates"
            ]
        )
        for x
        in sequence_summaries
    )

    total_adaptation_loss_count = sum(
        int(
            x[
                "adaptation"
            ][
                "adaptation_loss_count"
            ]
        )
        for x
        in sequence_summaries
    )

    total_temporal_memory_refresh_frames = sum(
        int(
            x[
                "adaptation"
            ][
                "temporal_memory_refresh_frames"
            ]
        )
        for x
        in sequence_summaries
    )

    total_strict_t1_pair_frames = sum(
        int(
            x[
                "adaptation"
            ][
                "strict_t1_pair_frames"
            ]
        )
        for x
        in sequence_summaries
    )

    total_strict_t1_pair_objects = sum(
        int(
            x[
                "adaptation"
            ][
                "strict_t1_pair_objects_total"
            ]
        )
        for x
        in sequence_summaries
    )

    total_temporal_active_updates = sum(
        int(
            x[
                "adaptation"
            ][
                "temporal_active_updates"
            ]
        )
        for x
        in sequence_summaries
    )

    total_temporal_loss_count = sum(
        int(
            x[
                "adaptation"
            ][
                "temporal_loss_count"
            ]
        )
        for x
        in sequence_summaries
    )

    total_projection_applied_updates = sum(
        int(
            x[
                "adaptation"
            ][
                "projection_applied_updates"
            ]
        )
        for x
        in sequence_summaries
    )

    total_norm_bound_applied_updates = sum(
        int(
            x[
                "adaptation"
            ][
                "norm_bound_applied_updates"
            ]
        )
        for x
        in sequence_summaries
    )

    reliability_weighted_sum = sum(
        float(
            x[
                "adaptation"
            ][
                "reliability_mean"
            ]
        )
        * int(
            x[
                "adaptation"
            ][
                "reliability_evaluated_frames"
            ]
        )
        for x
        in sequence_summaries
        if (
            x[
                "adaptation"
            ][
                "reliability_mean"
            ]
            is not None
        )
    )

    adaptation_loss_weighted_sum = sum(
        float(
            x[
                "adaptation"
            ][
                "adaptation_loss_mean"
            ]
        )
        * int(
            x[
                "adaptation"
            ][
                "adaptation_loss_count"
            ]
        )
        for x
        in sequence_summaries
        if (
            x[
                "adaptation"
            ][
                "adaptation_loss_mean"
            ]
            is not None
        )
    )

    temporal_loss_weighted_sum = sum(
        float(
            x[
                "adaptation"
            ][
                "temporal_loss_mean"
            ]
        )
        * int(
            x[
                "adaptation"
            ][
                "temporal_loss_count"
            ]
        )
        for x
        in sequence_summaries
        if (
            x[
                "adaptation"
            ][
                "temporal_loss_mean"
            ]
            is not None
        )
    )

    reliability_mins = [
        float(
            x[
                "adaptation"
            ][
                "reliability_min"
            ]
        )
        for x
        in sequence_summaries
        if (
            x[
                "adaptation"
            ][
                "reliability_min"
            ]
            is not None
        )
    ]

    reliability_maxs = [
        float(
            x[
                "adaptation"
            ][
                "reliability_max"
            ]
        )
        for x
        in sequence_summaries
        if (
            x[
                "adaptation"
            ][
                "reliability_max"
            ]
            is not None
        )
    ]

    max_nonzero_gradient_tensors = max(
        int(
            x[
                "adaptation"
            ][
                "max_nonzero_gradient_tensor_count"
            ]
        )
        for x
        in sequence_summaries
    )

    total_forbidden_gradient_tensors = sum(
        int(
            x[
                "adaptation"
            ][
                "forbidden_gradient_tensor_count_total"
            ]
        )
        for x
        in sequence_summaries
    )


    if (
        total_reliability_frames
        != chronological_frames
    ):
        raise RuntimeError(
            "Dataset-level reliability frame-count mismatch."
        )

    if (
        total_accepted_frames
        + total_rejected_frames
        != total_reliability_frames
    ):
        raise RuntimeError(
            "Dataset-level reliability gate accounting mismatch."
        )

    if (
        total_optimizer_steps
        != total_reliability_frames
        or total_ema_updates
        != total_reliability_frames
        or total_adaptation_loss_count
        != total_reliability_frames
    ):
        raise RuntimeError(
            "Dataset-level adaptation update accounting mismatch."
        )

    if (
        total_forbidden_gradient_tensors
        != 0
    ):
        raise RuntimeError(
            "Dataset-level forbidden adaptive gradient detected."
        )


    if (
        total_temporal_memory_refresh_frames
        != chronological_frames
    ):
        raise RuntimeError(
            "Dataset-level temporal memory refresh mismatch."
        )

    if (
        total_temporal_loss_count
        != total_temporal_active_updates
    ):
        raise RuntimeError(
            "Dataset-level temporal loss/update accounting mismatch."
        )

    if (
        total_temporal_active_updates
        > total_optimizer_steps
    ):
        raise RuntimeError(
            "Dataset-level temporal updates exceed optimizer steps."
        )

    if (
        total_projection_applied_updates
        > total_temporal_active_updates
        or total_norm_bound_applied_updates
        > total_temporal_active_updates
    ):
        raise RuntimeError(
            "Dataset-level M3 gradient-rule accounting mismatch."
        )

    if (
        total_strict_t1_pair_frames
        > total_temporal_memory_refresh_frames
    ):
        raise RuntimeError(
            "Dataset-level strict t-1 pair-frame accounting mismatch."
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
            True,

        "matched_control":
            "EXP-036C_YOLO11s_UADETRAC_Train_UnfusedSourceOnly_Control",

        "reliability_signal":
            "raw_top25_mean",

        "tau_R":
            TAU_R,

        "trainable_prefix":
            TRAINABLE_PREFIX,

        "trainable_tensor_count":
            EXPECTED_TRAINABLE_TENSORS,

        "trainable_parameter_count":
            EXPECTED_TRAINABLE_PARAMS,

        "ema_alpha":
            EMA_ALPHA,

        "d047_sha256":
            EXPECTED_SHA256[
                "d047"
            ],

        "d049_sha256":
            EXPECTED_SHA256[
                "d049"
            ],

        "exp036c_final_freeze_sha256":
            EXPECTED_SHA256[
                "exp036c_final_freeze"
            ],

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

        "adaptation_accounting": {
            "enabled":
                True,

            "reliability_signal":
                "raw_top25_mean",

            "tau_R":
                TAU_R,

            "topk_reliability":
                TOPK_R,

            "topk_teacher":
                TOPK_T,

            "chronological_frames_evaluated":
                total_reliability_frames,

            "accepted_frames":
                total_accepted_frames,

            "rejected_frames":
                total_rejected_frames,

            "acceptance_fraction":
                (
                    total_accepted_frames
                    / total_reliability_frames
                    if total_reliability_frames > 0
                    else None
                ),

            "optimizer_steps":
                total_optimizer_steps,

            "ema_updates":
                total_ema_updates,

            "reliability_mean":
                (
                    reliability_weighted_sum
                    / total_reliability_frames
                    if total_reliability_frames > 0
                    else None
                ),

            "reliability_min":
                (
                    min(
                        reliability_mins
                    )
                    if reliability_mins
                    else None
                ),

            "reliability_max":
                (
                    max(
                        reliability_maxs
                    )
                    if reliability_maxs
                    else None
                ),

            "adaptation_loss_mean":
                (
                    adaptation_loss_weighted_sum
                    / total_adaptation_loss_count
                    if total_adaptation_loss_count > 0
                    else None
                ),

            "adaptation_loss_count":
                total_adaptation_loss_count,

            "temporal_memory_semantics":
                (
                    "STRICT_T_MINUS_1_REPLACE_EVERY_FRAME_"
                    "INCLUDING_REJECTED"
                ),

            "temporal_key":
                "(primary_class_id, track_id)",

            "temporal_target":
                "DETACHED_PREUPDATE_EMA_TEACHER",

            "temporal_student_view":
                "SAME_M2_PHOTOMETRIC_STUDENT_FORWARD",

            "temporal_objective":
                "BERNOULLI_JS_ALL_4_SOURCE_SCORE_CHANNELS",

            "gradient_combination":
                (
                    "GLOBAL_M2_ANCHORED_CONFLICT_PROJECTION_"
                    "WITH_NORM_BOUNDING"
                ),

            "gradient_space_parameter_count":
                EXPECTED_TRAINABLE_PARAMS,

            "temporal_memory_refresh_frames":
                total_temporal_memory_refresh_frames,

            "strict_t1_pair_frames":
                total_strict_t1_pair_frames,

            "strict_t1_pair_objects_total":
                total_strict_t1_pair_objects,

            "temporal_active_updates":
                total_temporal_active_updates,

            "updates_without_temporal_pair":
                (
                    total_optimizer_steps
                    - total_temporal_active_updates
                ),

            "temporal_loss_mean":
                (
                    temporal_loss_weighted_sum
                    / total_temporal_loss_count
                    if total_temporal_loss_count > 0
                    else None
                ),

            "temporal_loss_count":
                total_temporal_loss_count,

            "projection_applied_updates":
                total_projection_applied_updates,

            "norm_bound_applied_updates":
                total_norm_bound_applied_updates,

            "max_nonzero_gradient_tensor_count":
                max_nonzero_gradient_tensors,

            "forbidden_gradient_tensor_count_total":
                total_forbidden_gradient_tensors,

            "trainable_prefix":
                TRAINABLE_PREFIX,

            "trainable_tensor_count":
                EXPECTED_TRAINABLE_TENSORS,

            "trainable_parameter_count":
                EXPECTED_TRAINABLE_PARAMS,

            "photometric_even_factor":
                EVEN_FACTOR,

            "photometric_odd_factor":
                ODD_FACTOR,

            "ema_alpha":
                EMA_ALPHA,

            "adam_lr":
                ADAM_LR,

            "adam_betas":
                ADAM_BETAS,

            "adam_eps":
                ADAM_EPS,

            "adam_weight_decay":
                ADAM_WEIGHT_DECAY,

            "same_frame_reprediction":
                False,

            "cross_sequence_carryover":
                False,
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
        "EXP038_COMPLETE=PASS"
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
            "EXP-038 ungated M3 temporal-consistency "
            "adaptation on UA-DETRAC Train."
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
