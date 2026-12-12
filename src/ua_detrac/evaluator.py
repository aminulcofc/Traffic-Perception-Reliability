"""Frame-level UA-DETRAC evaluation primitives under frozen D042 rules."""

from __future__ import annotations

import numpy as np

from .geometry import BoxXYXY, prediction_ignored_fraction


IGNORE_SUPPRESSION_THRESHOLD = 0.50


def keep_predictions_outside_ignore(
    pred_boxes: np.ndarray,
    ignored_regions: list[BoxXYXY],
) -> np.ndarray:
    """Return boolean keep-mask after frozen ignored-region suppression.

    A valid prediction is suppressed when the union of explicit ignored
    regions covers >= 50% of its area. Coverage < 50% remains evaluable.
    """
    pred_boxes = np.asarray(pred_boxes, dtype=np.float32)

    if pred_boxes.size == 0:
        return np.zeros((0,), dtype=bool)

    pred_boxes = pred_boxes.reshape(-1, 4)
    keep = np.ones((len(pred_boxes),), dtype=bool)

    for index, box in enumerate(pred_boxes):
        x1, y1, x2, y2 = map(float, box)

        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                f"Non-positive prediction rectangle at index {index}: "
                f"{(x1, y1, x2, y2)}"
            )

        ignored_fraction = prediction_ignored_fraction(
            (x1, y1, x2, y2),
            ignored_regions,
        )

        if ignored_fraction >= IGNORE_SUPPRESSION_THRESHOLD:
            keep[index] = False

    return keep

from .metrics import match_predictions


def evaluate_frame_predictions(
    pred_boxes: np.ndarray,
    pred_confidences: np.ndarray,
    pred_classes: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    ignored_regions: list[BoxXYXY],
) -> dict:
    """Filter ignored predictions, then perform frozen class-aware IoU matching."""
    pred_boxes = np.asarray(pred_boxes, dtype=np.float32)
    pred_confidences = np.asarray(pred_confidences, dtype=np.float32).reshape(-1)
    pred_classes = np.asarray(pred_classes, dtype=np.float32).reshape(-1)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32)
    gt_classes = np.asarray(gt_classes, dtype=np.float32).reshape(-1)

    if pred_boxes.size == 0:
        pred_boxes = np.empty((0, 4), dtype=np.float32)
    else:
        pred_boxes = pred_boxes.reshape(-1, 4)

    if gt_boxes.size == 0:
        gt_boxes = np.empty((0, 4), dtype=np.float32)
    else:
        gt_boxes = gt_boxes.reshape(-1, 4)

    if not (
        len(pred_boxes) == len(pred_confidences) == len(pred_classes)
    ):
        raise ValueError("Prediction box/confidence/class count mismatch.")

    if len(gt_boxes) != len(gt_classes):
        raise ValueError("GT box/class count mismatch.")

    keep = keep_predictions_outside_ignore(
        pred_boxes,
        ignored_regions,
    )

    kept_boxes = pred_boxes[keep]
    kept_confidences = pred_confidences[keep]
    kept_classes = pred_classes[keep]

    correct = match_predictions(
        kept_boxes,
        kept_classes,
        gt_boxes,
        gt_classes,
    )

    return {
        "keep_mask": keep,
        "pred_boxes": kept_boxes,
        "pred_confidences": kept_confidences,
        "pred_classes": kept_classes,
        "correct": correct,
        "target_classes": gt_classes,
    }

from .annotations import SequenceAnnotations


def evaluate_sequence_predictions(
    annotations: SequenceAnnotations,
    predictions_by_frame: dict[int, dict],
) -> dict:
    """Accumulate metric sufficient statistics over XML-present frames only."""
    eligible_frames = annotations.xml_present_frames
    eligible_set = set(eligible_frames)

    unexpected_frames = sorted(set(predictions_by_frame) - eligible_set)
    if unexpected_frames:
        raise ValueError(
            "Predictions supplied for XML-omitted/ineligible frames: "
            f"{unexpected_frames[:10]}"
        )

    gt_by_frame: dict[int, list] = {frame_num: [] for frame_num in eligible_frames}
    for gt in annotations.primary_ground_truth:
        if gt.frame_num not in gt_by_frame:
            raise ValueError(
                f"Primary GT references non-eligible frame {gt.frame_num}."
            )
        gt_by_frame[gt.frame_num].append(gt)

    correct_parts = []
    confidence_parts = []
    pred_class_parts = []
    target_class_parts = []

    evaluated_frames = 0
    frames_with_predictions = 0
    retained_predictions = 0
    suppressed_predictions = 0
    primary_gt_count = 0

    for frame_num in eligible_frames:
        frame_predictions = predictions_by_frame.get(frame_num)

        if frame_predictions is None:
            pred_boxes = np.empty((0, 4), dtype=np.float32)
            pred_confidences = np.empty((0,), dtype=np.float32)
            pred_classes = np.empty((0,), dtype=np.float32)
        else:
            pred_boxes = np.asarray(
                frame_predictions["boxes"], dtype=np.float32
            )
            pred_confidences = np.asarray(
                frame_predictions["confidences"], dtype=np.float32
            )
            pred_classes = np.asarray(
                frame_predictions["classes"], dtype=np.float32
            )

            if len(pred_confidences.reshape(-1)) > 0:
                frames_with_predictions += 1

        frame_gt = gt_by_frame[frame_num]
        gt_boxes = np.asarray(
            [gt.box for gt in frame_gt], dtype=np.float32
        ).reshape(-1, 4)
        gt_classes = np.asarray(
            [gt.class_id for gt in frame_gt], dtype=np.float32
        )

        frame_result = evaluate_frame_predictions(
            pred_boxes,
            pred_confidences,
            pred_classes,
            gt_boxes,
            gt_classes,
            annotations.ignored_regions,
        )

        evaluated_frames += 1
        primary_gt_count += len(frame_gt)
        retained_predictions += len(frame_result["pred_classes"])
        suppressed_predictions += int(
            (~frame_result["keep_mask"]).sum()
        )

        correct_parts.append(frame_result["correct"])
        confidence_parts.append(frame_result["pred_confidences"])
        pred_class_parts.append(frame_result["pred_classes"])
        target_class_parts.append(frame_result["target_classes"])

    correct = (
        np.concatenate(correct_parts, axis=0)
        if correct_parts
        else np.zeros((0, 10), dtype=bool)
    )
    confidences = (
        np.concatenate(confidence_parts)
        if confidence_parts
        else np.empty((0,), dtype=np.float32)
    )
    pred_classes = (
        np.concatenate(pred_class_parts)
        if pred_class_parts
        else np.empty((0,), dtype=np.float32)
    )
    target_classes = (
        np.concatenate(target_class_parts)
        if target_class_parts
        else np.empty((0,), dtype=np.float32)
    )

    return {
        "sequence_name": annotations.sequence_name,
        "evaluated_frames": evaluated_frames,
        "frames_with_predictions": frames_with_predictions,
        "primary_gt_count": primary_gt_count,
        "retained_predictions": retained_predictions,
        "suppressed_predictions": suppressed_predictions,
        "correct": correct,
        "confidences": confidences,
        "pred_classes": pred_classes,
        "target_classes": target_classes,
    }


def aggregate_sequence_results(
    sequence_results: list[dict],
) -> dict:
    """Concatenate sequence sufficient statistics for dataset-level AP."""
    if not sequence_results:
        raise ValueError("At least one sequence result is required.")

    sequence_names = [result["sequence_name"] for result in sequence_results]

    if len(sequence_names) != len(set(sequence_names)):
        raise ValueError("Duplicate sequence names in dataset aggregation.")

    correct_parts = []
    confidence_parts = []
    pred_class_parts = []
    target_class_parts = []

    total_frames = 0
    frames_with_predictions = 0
    primary_gt_count = 0
    retained_predictions = 0
    suppressed_predictions = 0

    for result in sequence_results:
        correct = np.asarray(result["correct"], dtype=bool)
        confidences = np.asarray(
            result["confidences"], dtype=np.float32
        ).reshape(-1)
        pred_classes = np.asarray(
            result["pred_classes"], dtype=np.float32
        ).reshape(-1)
        target_classes = np.asarray(
            result["target_classes"], dtype=np.float32
        ).reshape(-1)

        if correct.ndim != 2 or correct.shape[1] != 10:
            raise ValueError(
                f"Invalid correct shape for {result['sequence_name']}: "
                f"{correct.shape}"
            )

        if not (
            len(correct) == len(confidences) == len(pred_classes)
        ):
            raise ValueError(
                f"Prediction metric-array mismatch for "
                f"{result['sequence_name']}."
            )

        if len(target_classes) != int(result["primary_gt_count"]):
            raise ValueError(
                f"Target-class/GT-count mismatch for "
                f"{result['sequence_name']}."
            )

        correct_parts.append(correct)
        confidence_parts.append(confidences)
        pred_class_parts.append(pred_classes)
        target_class_parts.append(target_classes)

        total_frames += int(result["evaluated_frames"])
        frames_with_predictions += int(result["frames_with_predictions"])
        primary_gt_count += int(result["primary_gt_count"])
        retained_predictions += int(result["retained_predictions"])
        suppressed_predictions += int(result["suppressed_predictions"])

    correct = np.concatenate(correct_parts, axis=0)
    confidences = np.concatenate(confidence_parts)
    pred_classes = np.concatenate(pred_class_parts)
    target_classes = np.concatenate(target_class_parts)

    return {
        "sequence_names": sequence_names,
        "sequence_results": sequence_results,
        "sequence_count": len(sequence_results),
        "evaluated_frames": total_frames,
        "frames_with_predictions": frames_with_predictions,
        "primary_gt_count": primary_gt_count,
        "retained_predictions": retained_predictions,
        "suppressed_predictions": suppressed_predictions,
        "correct": correct,
        "confidences": confidences,
        "pred_classes": pred_classes,
        "target_classes": target_classes,
    }
