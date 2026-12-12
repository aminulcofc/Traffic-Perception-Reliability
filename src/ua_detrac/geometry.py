"""Geometry primitives for the frozen UA-DETRAC thesis evaluation protocol.

This module implements thesis-owned dataset-specific geometry rules.
Raw annotation files are never modified.
"""

from __future__ import annotations

from typing import Tuple


BoxXYXY = Tuple[float, float, float, float]


def xml_ltwh_to_xyxy(
    left: float,
    top: float,
    width: float,
    height: float,
) -> BoxXYXY:
    """Convert UA-DETRAC XML LTWH to continuous zero-based XYXY.

    Frozen D042 convention:
        x1 = left - 1
        y1 = top - 1
        x2 = x1 + width
        y2 = y1 + height

    No rounding or clipping is performed.
    Width and height must be strictly positive.
    """
    left = float(left)
    top = float(top)
    width = float(width)
    height = float(height)

    if width <= 0.0 or height <= 0.0:
        raise ValueError(
            f"Non-positive box extent: width={width}, height={height}"
        )

    x1 = left - 1.0
    y1 = top - 1.0
    x2 = x1 + width
    y2 = y1 + height

    return x1, y1, x2, y2

def rectangle_union_area(rectangles: list[BoxXYXY]) -> float:
    """Return exact union area of axis-aligned continuous rectangles.

    Overlapping regions are counted once.
    Non-positive rectangles are rejected.
    """
    if not rectangles:
        return 0.0

    checked: list[BoxXYXY] = []

    for rect in rectangles:
        x1, y1, x2, y2 = map(float, rect)

        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Non-positive rectangle: {rect}")

        checked.append((x1, y1, x2, y2))

    xs = sorted({x for r in checked for x in (r[0], r[2])})
    area = 0.0

    for xa, xb in zip(xs[:-1], xs[1:]):
        if xb <= xa:
            continue

        intervals = [
            (y1, y2)
            for x1, y1, x2, y2 in checked
            if x1 < xb and x2 > xa
        ]

        if not intervals:
            continue

        intervals.sort()

        merged_y = 0.0
        current_start, current_end = intervals[0]

        for start, end in intervals[1:]:
            if start <= current_end:
                current_end = max(current_end, end)
            else:
                merged_y += current_end - current_start
                current_start, current_end = start, end

        merged_y += current_end - current_start
        area += (xb - xa) * merged_y

    return area


def prediction_ignored_fraction(
    prediction: BoxXYXY,
    ignored_regions: list[BoxXYXY],
) -> float:
    """Return fraction of prediction area covered by union of ignored regions."""
    px1, py1, px2, py2 = map(float, prediction)

    if px2 <= px1 or py2 <= py1:
        raise ValueError(f"Non-positive prediction rectangle: {prediction}")

    prediction_area = (px2 - px1) * (py2 - py1)

    intersections: list[BoxXYXY] = []

    for ix1, iy1, ix2, iy2 in ignored_regions:
        ix1, iy1, ix2, iy2 = map(float, (ix1, iy1, ix2, iy2))

        if ix2 <= ix1 or iy2 <= iy1:
            raise ValueError(
                f"Non-positive ignored rectangle: {(ix1, iy1, ix2, iy2)}"
            )

        x1 = max(px1, ix1)
        y1 = max(py1, iy1)
        x2 = min(px2, ix2)
        y2 = min(py2, iy2)

        if x2 > x1 and y2 > y1:
            intersections.append((x1, y1, x2, y2))

    covered_area = rectangle_union_area(intersections)

    return covered_area / prediction_area
