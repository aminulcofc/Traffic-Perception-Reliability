"""Frozen D043 degenerate post-clipping prediction policy.

Scientific authority:
docs/project_management/
UA-DETRAC-D043-DEGENERATE-PREDICTION-POLICY.md

Frozen protocol SHA256:
C749856FF072FAF93D75E6CAAAF7ED29095F7BCF09B88A4635FF18207295E78E

This module contains geometry-only prediction filtering.
It must not use GT, ignored regions, AP, class-specific rules,
confidence-specific rules, or target-label information.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


D043_PROTOCOL_SHA256 = (
    "C749856FF072FAF93D75E6CAAAF7ED29095F7BCF09B88A4635FF18207295E78E"
)


@dataclass(frozen=True)
class DegenerateFilterResult:
    """Result of frozen D043 post-clipping geometry validation."""

    boxes: np.ndarray
    confidences: np.ndarray
    classes: np.ndarray
    valid_mask: np.ndarray
    raw_primary_prediction_count: int
    degenerate_postclip_count: int
    positive_area_prediction_count: int


def filter_degenerate_postclip_predictions(
    boxes: np.ndarray,
    confidences: np.ndarray,
    classes: np.ndarray,
) -> DegenerateFilterResult:
    """Apply the frozen D043 geometry-only validity rule.

    A returned post-clipping prediction is evaluable only when:

        x2 - x1 > 0
        AND
        y2 - y1 > 0

    Predictions with non-positive visible width or height are excluded.

    Positive-area prediction coordinates, confidences, classes, ordering,
    and dtypes are preserved exactly.

    Non-finite prediction data are not covered by D043 and therefore raise
    rather than being silently filtered.
    """

    boxes = np.asarray(boxes)
    confidences = np.asarray(confidences)
    classes = np.asarray(classes)

    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(
            f"boxes must have shape (N, 4); got {boxes.shape}"
        )

    confidences = confidences.reshape(-1)
    classes = classes.reshape(-1)

    n = len(boxes)

    if len(confidences) != n or len(classes) != n:
        raise ValueError(
            "Prediction-array length mismatch: "
            f"boxes={n}, confidences={len(confidences)}, "
            f"classes={len(classes)}"
        )

    if not np.all(np.isfinite(boxes)):
        raise ValueError(
            "Non-finite prediction geometry is outside frozen D043 scope."
        )

    if not np.all(np.isfinite(confidences)):
        raise ValueError(
            "Non-finite prediction confidence is outside frozen D043 scope."
        )

    if not np.all(np.isfinite(classes)):
        raise ValueError(
            "Non-finite prediction class is outside frozen D043 scope."
        )

    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]

    valid_mask = (widths > 0) & (heights > 0)

    filtered_boxes = boxes[valid_mask]
    filtered_confidences = confidences[valid_mask]
    filtered_classes = classes[valid_mask]

    raw_count = int(n)
    positive_count = int(valid_mask.sum())
    degenerate_count = int(raw_count - positive_count)

    if raw_count != positive_count + degenerate_count:
        raise RuntimeError("D043 accounting invariant failed.")

    return DegenerateFilterResult(
        boxes=filtered_boxes,
        confidences=filtered_confidences,
        classes=filtered_classes,
        valid_mask=valid_mask,
        raw_primary_prediction_count=raw_count,
        degenerate_postclip_count=degenerate_count,
        positive_area_prediction_count=positive_count,
    )
