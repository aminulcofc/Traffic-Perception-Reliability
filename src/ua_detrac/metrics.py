"""Detection metric primitives for the UA-DETRAC thesis evaluator."""

from __future__ import annotations

import numpy as np
import torch

from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import box_iou


IOU_THRESHOLDS = torch.linspace(0.50, 0.95, 10)


def match_predictions(
    pred_boxes: np.ndarray,
    pred_classes: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
) -> np.ndarray:
    """Return class-aware one-to-one correctness over IoU 0.50:0.05:0.95.

    Boxes must use the frozen continuous 0-based XYXY convention.
    Matching delegates to pinned Ultralytics 8.4.131 with use_scipy=False.
    """
    pred_boxes = np.asarray(pred_boxes, dtype=np.float32)
    pred_classes = np.asarray(pred_classes, dtype=np.float32)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32)
    gt_classes = np.asarray(gt_classes, dtype=np.float32)

    if pred_boxes.size == 0:
        return np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)

    pred_boxes = pred_boxes.reshape(-1, 4)
    pred_classes = pred_classes.reshape(-1)

    if len(pred_boxes) != len(pred_classes):
        raise ValueError("Prediction box/class count mismatch.")

    if gt_boxes.size == 0:
        return np.zeros((len(pred_boxes), len(IOU_THRESHOLDS)), dtype=bool)

    gt_boxes = gt_boxes.reshape(-1, 4)
    gt_classes = gt_classes.reshape(-1)

    if len(gt_boxes) != len(gt_classes):
        raise ValueError("GT box/class count mismatch.")

    pred_tensor = torch.from_numpy(pred_boxes)
    gt_tensor = torch.from_numpy(gt_boxes)

    iou = box_iou(gt_tensor, pred_tensor)

    validator = DetectionValidator.__new__(DetectionValidator)
    validator.iouv = IOU_THRESHOLDS

    correct = validator.match_predictions(
        torch.from_numpy(pred_classes),
        torch.from_numpy(gt_classes),
        iou,
        use_scipy=False,
    )

    return correct.cpu().numpy().astype(bool, copy=False)

from ultralytics.utils.metrics import ap_per_class


def summarize_ap(
    correct: np.ndarray,
    confidences: np.ndarray,
    pred_classes: np.ndarray,
    target_classes: np.ndarray,
) -> dict:
    """Compute frozen primary car/bus AP summaries using Ultralytics 8.4.131."""
    correct = np.asarray(correct, dtype=bool)
    confidences = np.asarray(confidences, dtype=np.float32).reshape(-1)
    pred_classes = np.asarray(pred_classes, dtype=np.float32).reshape(-1)
    target_classes = np.asarray(target_classes, dtype=np.float32).reshape(-1)

    if correct.ndim != 2 or correct.shape[1] != len(IOU_THRESHOLDS):
        raise ValueError("correct must have shape (N, 10).")

    if not (len(correct) == len(confidences) == len(pred_classes)):
        raise ValueError("Prediction metric-array count mismatch.")

    if len(target_classes) == 0:
        raise ValueError("AP summary requires at least one target class.")

    target_class_ids = set(target_classes.astype(int).tolist())
    required_class_ids = {0, 1}

    if target_class_ids != required_class_ids:
        raise ValueError(
            "Primary car/bus AP summary requires GT for exactly class IDs {0, 1}; "
            f"observed {sorted(target_class_ids)}."
        )

    results = ap_per_class(
        correct,
        confidences,
        pred_classes,
        target_classes,
        names={0: "car", 1: "bus"},
    )

    ap = results[5]
    class_indices = results[6].astype(int)

    per_class = {}

    for row, class_id in enumerate(class_indices):
        class_name = {0: "car", 1: "bus"}.get(class_id, str(class_id))

        per_class[class_name] = {
            "ap50": float(ap[row, 0]),
            "ap70": float(ap[row, 4]),
            "ap75": float(ap[row, 5]),
            "map50_95": float(ap[row].mean()),
        }

    return {
        "per_class": per_class,
        "map50": float(ap[:, 0].mean()),
        "map70": float(ap[:, 4].mean()),
        "map75": float(ap[:, 5].mean()),
        "map50_95": float(ap.mean()),
        "evaluated_class_ids": class_indices.tolist(),
    }
