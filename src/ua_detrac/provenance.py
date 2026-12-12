"""Implementation provenance for the frozen UA-DETRAC thesis evaluator."""

from __future__ import annotations

import ultralytics

from .inference import (
    EXPECTED_ULTRALYTICS_VERSION,
    FROZEN_INFERENCE_CONFIG,
    SOURCE_CHECKPOINT_SHA256,
)
from .metrics import IOU_THRESHOLDS


def evaluator_provenance() -> dict:
    """Return reproducibility metadata for UA-DETRAC detector evaluation."""
    if ultralytics.__version__ != EXPECTED_ULTRALYTICS_VERSION:
        raise RuntimeError(
            "Ultralytics version mismatch: "
            f"expected {EXPECTED_ULTRALYTICS_VERSION}, "
            f"got {ultralytics.__version__}"
        )

    return {
        "ultralytics_version": ultralytics.__version__,
        "source_checkpoint_sha256": SOURCE_CHECKPOINT_SHA256,
        "inference": {
            "imgsz": FROZEN_INFERENCE_CONFIG.imgsz,
            "conf": FROZEN_INFERENCE_CONFIG.conf,
            "nms_iou": FROZEN_INFERENCE_CONFIG.nms_iou,
            "agnostic_nms": FROZEN_INFERENCE_CONFIG.agnostic_nms,
            "max_det": FROZEN_INFERENCE_CONFIG.max_det,
        },
        "evaluation_iou_thresholds": [
            round(float(x), 2) for x in IOU_THRESHOLDS.cpu().tolist()
        ],
        "iou_primitive": "ultralytics.utils.metrics.box_iou",
        "matching_primitive": (
            "ultralytics.models.yolo.detect.val."
            "DetectionValidator.match_predictions"
        ),
        "matching_use_scipy": False,
        "matching_rule": "class-aware one-to-one; IoU >= threshold",
        "ap_primitive": "ultralytics.utils.metrics.ap_per_class",
        "ap_integration": (
            "installed Ultralytics 8.4.131 101-point "
            "interpolated precision envelope"
        ),
        "protocol_name": "UA-DETRAC Thesis Sequential Evaluation Protocol",
    }
