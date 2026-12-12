"""Frozen detector-to-UA-DETRAC primary taxonomy mapping."""

from __future__ import annotations

import numpy as np

SOURCE_MODEL_CLASSES = {
    0: "car",
    1: "truck",
    2: "bus",
    3: "motorcycle",
}

PRIMARY_EVALUATOR_CLASSES = {
    0: "car",
    1: "bus",
}

SOURCE_TO_PRIMARY = {
    0: 0,  # source car -> evaluator car
    2: 1,  # source bus -> evaluator bus
}


def map_source_predictions_to_primary(
    boxes: np.ndarray,
    confidences: np.ndarray,
    source_classes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep shared car/bus predictions and map them to evaluator class IDs."""
    boxes = np.asarray(boxes, dtype=np.float32)
    confidences = np.asarray(confidences, dtype=np.float32).reshape(-1)
    source_classes = np.asarray(source_classes, dtype=np.float32).reshape(-1)

    if boxes.size == 0:
        boxes = np.empty((0, 4), dtype=np.float32)
    else:
        boxes = boxes.reshape(-1, 4)

    if not (len(boxes) == len(confidences) == len(source_classes)):
        raise ValueError("Source prediction box/confidence/class count mismatch.")

    source_class_ids = source_classes.astype(int)

    if not np.all(source_classes == source_class_ids):
        raise ValueError("Source prediction class IDs must be integer-valued.")

    unknown = sorted(set(source_class_ids.tolist()) - set(SOURCE_MODEL_CLASSES))
    if unknown:
        raise ValueError(f"Unknown source-model class IDs: {unknown}")

    keep = np.isin(source_class_ids, list(SOURCE_TO_PRIMARY))

    mapped_classes = np.asarray(
        [SOURCE_TO_PRIMARY[class_id] for class_id in source_class_ids[keep]],
        dtype=np.float32,
    )

    return (
        boxes[keep],
        confidences[keep],
        mapped_classes,
    )
