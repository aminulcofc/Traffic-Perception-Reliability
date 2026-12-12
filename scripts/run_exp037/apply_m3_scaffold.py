from pathlib import Path

target = Path(r".\scripts\run_exp037\run_exp037.py")
text = target.read_text(encoding="utf-8")

ancestor_hash = "4051E5CFC14139E5292471E2F56C9F11585A1B9B8C2966E2405FF308F74D9DB6"

import hashlib
actual = hashlib.sha256(target.read_bytes()).hexdigest().upper()
if actual != ancestor_hash:
    raise RuntimeError(f"Unexpected EXP-037 ancestor hash: {actual}")

text = text.replace(
"""import torch
import torch.nn.functional as F

import scripts.run_exp035.run_exp035 as exp035
""",
"""import torch
import torch.nn.functional as F
from ultralytics.utils import nms, ops

import scripts.run_exp035.run_exp035 as exp035
"""
)

text = text.replace(
"""from src.ua_detrac.metrics import (
    summarize_ap,
)
""",
"""from src.ua_detrac.metrics import (
    summarize_ap,
)
from src.ua_detrac.inference import (
    FROZEN_INFERENCE_CONFIG,
    verify_source_model_taxonomy,
)
"""
)

text = text.replace(
"""from scripts.run_exp036.unfused_inference import (
    load_unfused_source_model,
    predict_primary_frame_unfused,
    preprocess_bgr_unfused,
    verify_unfused_structure,
)
""",
"""from scripts.run_exp036.unfused_inference import (
    load_unfused_source_model,
    preprocess_bgr_unfused,
    verify_unfused_structure,
)
"""
)

text = text.replace(
"""EXPERIMENT_ID = (
    "EXP-036_YOLO11s_UADETRAC_Train_"
    "CausalReliabilityEMA_ByteTrack"
)
""",
"""EXPERIMENT_ID = "EXP-037"
"""
)

marker = """EXP036C_RUNNER_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "run_exp036"
    / "run_exp036c.py"
)


EXPECTED_SHA256 = {
"""

replacement = """EXP036C_RUNNER_PATH = (
    PROJECT_ROOT
    / "scripts"
    / "run_exp036"
    / "run_exp036c.py"
)

DECISION_LOG_PATH = (
    PROJECT_ROOT
    / "docs"
    / "project_management"
    / "DECISION_LOG.md"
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
"""

if marker not in text:
    raise RuntimeError("Path insertion marker not found.")
text = text.replace(marker, replacement, 1)

marker = '''    "unfused_inference":
        "66BF0C7F6BFEC1D9A81A87D5458DCA038635B9F120B0C25AB5AF2AD271E77A3E",
}
'''

replacement = '''    "unfused_inference":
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
'''

if marker not in text:
    raise RuntimeError("Hash insertion marker not found.")
text = text.replace(marker, replacement, 1)

marker = """PRIMARY_CLASS_NAMES = {
    0: "car",
    1: "bus",
}

TAU_R = 0.7732236981391907
"""

replacement = """PRIMARY_CLASS_NAMES = {
    0: "car",
    1: "bus",
}

SOURCE_TO_PRIMARY = {
    0: 0,
    2: 1,
}

TAU_R = 0.7732236981391907
"""

if marker not in text:
    raise RuntimeError("Taxonomy insertion marker not found.")
text = text.replace(marker, replacement, 1)

marker = '''        "unfused_inference":
            (
                PROJECT_ROOT
                / "scripts"
                / "run_exp036"
                / "unfused_inference.py"
            ),
    }
'''

replacement = '''        "unfused_inference":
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
'''

if marker not in text:
    raise RuntimeError("Frozen-input insertion marker not found.")
text = text.replace(marker, replacement, 1)

helper_marker = "\ndef initialize_adaptation_state():\n"

helpers = r'''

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
'''

if helper_marker not in text:
    raise RuntimeError("Helper insertion marker not found.")
text = text.replace(helper_marker, helpers + helper_marker, 1)

target.write_text(text, encoding="utf-8", newline="\n")

print("M3_SCAFFOLD_TRANSFORM_CREATED=PASS")
print(f"TARGET={target}")
