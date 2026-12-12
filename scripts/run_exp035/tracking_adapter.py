from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import ultralytics
import yaml

from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker


EXPECTED_ULTRALYTICS_VERSION = "8.4.131"

EXPECTED_BYTETRACK_SOURCE_SHA256 = (
    "8A0128E453B05F19693247B6B2BDEDFE"
    "33A89E9321F3C47671EB09289627932C"
)

EXPECTED_BYTETRACK_CONFIG_SHA256 = (
    "395701D947A749179DEE3E327B1181B7"
    "30C4CA98E7CAC5A2AB05280AAE573B8B"
)

EXPECTED_CONFIG = {
    "tracker_type": "bytetrack",
    "track_high_thresh": 0.25,
    "track_low_thresh": 0.10,
    "new_track_thresh": 0.25,
    "track_buffer": 30,
    "match_thresh": 0.80,
    "fuse_score": True,
}


@dataclass(frozen=True)
class FrameClassTrackingResult:
    """One class-specific ByteTrack result for one chronological frame."""

    class_id: int

    input_detection_count: int
    high_confidence_count: int
    low_confidence_count: int
    below_or_equal_low_count: int

    output_boxes: np.ndarray
    output_track_ids: np.ndarray
    output_confidences: np.ndarray
    output_class_ids: np.ndarray
    output_detection_indices: np.ndarray


@dataclass(frozen=True)
class FrameTrackingResult:
    """All class-specific tracker outputs for one frame."""

    per_class: dict[int, FrameClassTrackingResult]


def _sha256_file(
    path: Path,
) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def _bytetrack_config_path() -> Path:
    root = Path(
        ultralytics.__file__
    ).resolve().parent

    matches = sorted(
        root.rglob(
            "bytetrack.yaml"
        )
    )

    if len(matches) != 1:
        raise RuntimeError(
            "Expected exactly one installed bytetrack.yaml; "
            f"found {len(matches)}."
        )

    return matches[0]


def verify_bytetrack_provenance() -> dict:
    """Verify the exact frozen Ultralytics ByteTrack implementation/config."""

    if (
        ultralytics.__version__
        != EXPECTED_ULTRALYTICS_VERSION
    ):
        raise RuntimeError(
            "Ultralytics version mismatch: "
            f"expected {EXPECTED_ULTRALYTICS_VERSION}, "
            f"got {ultralytics.__version__}"
        )

    source_path = Path(
        inspect.getfile(
            BYTETracker
        )
    )

    source_sha256 = _sha256_file(
        source_path
    )

    if (
        source_sha256
        != EXPECTED_BYTETRACK_SOURCE_SHA256
    ):
        raise RuntimeError(
            "BYTETracker source SHA256 mismatch: "
            f"expected {EXPECTED_BYTETRACK_SOURCE_SHA256}, "
            f"got {source_sha256}"
        )

    config_path = (
        _bytetrack_config_path()
    )

    config_sha256 = _sha256_file(
        config_path
    )

    if (
        config_sha256
        != EXPECTED_BYTETRACK_CONFIG_SHA256
    ):
        raise RuntimeError(
            "bytetrack.yaml SHA256 mismatch: "
            f"expected {EXPECTED_BYTETRACK_CONFIG_SHA256}, "
            f"got {config_sha256}"
        )

    config = yaml.safe_load(
        config_path.read_text(
            encoding="utf-8"
        )
    )

    if config != EXPECTED_CONFIG:
        raise RuntimeError(
            "bytetrack.yaml content mismatch: "
            f"expected {EXPECTED_CONFIG}, "
            f"got {config}"
        )

    return {
        "ultralytics_version":
            ultralytics.__version__,

        "bytetrack_source_path":
            str(source_path),

        "bytetrack_source_sha256":
            source_sha256,

        "bytetrack_config_path":
            str(config_path),

        "bytetrack_config_sha256":
            config_sha256,

        "bytetrack_config":
            dict(config),
    }


def _tracker_args() -> SimpleNamespace:
    """Return a new argument namespace from the frozen stock config."""

    return SimpleNamespace(
        **EXPECTED_CONFIG
    )


def _validate_prediction_arrays(
    boxes: np.ndarray,
    confidences: np.ndarray,
    classes: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    boxes = np.asarray(
        boxes,
        dtype=np.float32,
    )

    confidences = np.asarray(
        confidences,
        dtype=np.float32,
    ).reshape(-1)

    classes = np.asarray(
        classes,
        dtype=np.float32,
    ).reshape(-1)

    if boxes.size == 0:
        boxes = np.empty(
            (0, 4),
            dtype=np.float32,
        )
    else:
        boxes = boxes.reshape(
            -1,
            4,
        )

    if not (
        len(boxes)
        == len(confidences)
        == len(classes)
    ):
        raise ValueError(
            "Prediction box/confidence/class count mismatch."
        )

    if not np.all(
        np.isfinite(boxes)
    ):
        raise ValueError(
            "Non-finite tracker-input geometry."
        )

    if not np.all(
        np.isfinite(confidences)
    ):
        raise ValueError(
            "Non-finite tracker-input confidence."
        )

    if not np.all(
        np.isfinite(classes)
    ):
        raise ValueError(
            "Non-finite tracker-input class."
        )

    if len(boxes):
        widths = (
            boxes[:, 2]
            - boxes[:, 0]
        )

        heights = (
            boxes[:, 3]
            - boxes[:, 1]
        )

        if not np.all(
            (widths > 0)
            & (heights > 0)
        ):
            raise ValueError(
                "Tracker input contains non-positive-area boxes; "
                "D043 filtering must run before this adapter."
            )

    return (
        boxes,
        confidences,
        classes,
    )


def _make_boxes(
    xyxy: np.ndarray,
    confidences: np.ndarray,
    class_id: int,
    orig_shape: tuple[int, int],
) -> Boxes:
    """Create Ultralytics Boxes without changing detector geometry/scores."""

    n = len(
        xyxy
    )

    if n == 0:
        data = np.empty(
            (0, 6),
            dtype=np.float32,
        )
    else:
        class_column = np.full(
            (n, 1),
            float(class_id),
            dtype=np.float32,
        )

        data = np.concatenate(
            [
                xyxy.astype(
                    np.float32,
                    copy=False,
                ),
                confidences.reshape(
                    -1,
                    1,
                ).astype(
                    np.float32,
                    copy=False,
                ),
                class_column,
            ],
            axis=1,
        )

    return Boxes(
        data,
        orig_shape=orig_shape,
    )


class PerClassByteTrack:
    """Independent frozen ByteTrack state for each requested class."""

    def __init__(
        self,
        class_ids: tuple[int, ...],
    ):
        verify_bytetrack_provenance()

        normalized = tuple(
            int(x)
            for x in class_ids
        )

        if not normalized:
            raise ValueError(
                "At least one class ID is required."
            )

        if len(
            normalized
        ) != len(
            set(normalized)
        ):
            raise ValueError(
                "Duplicate class IDs are not allowed."
            )

        self.class_ids = normalized

        self.trackers = {
            class_id:
                BYTETracker(
                    _tracker_args()
                )
            for class_id
            in self.class_ids
        }

    def update(
        self,
        boxes: np.ndarray,
        confidences: np.ndarray,
        classes: np.ndarray,
        orig_shape: tuple[int, int],
    ) -> FrameTrackingResult:
        """Advance every class-specific tracker by exactly one frame."""

        (
            boxes,
            confidences,
            classes,
        ) = _validate_prediction_arrays(
            boxes,
            confidences,
            classes,
        )

        unknown = sorted({
            int(x)
            for x in np.unique(
                classes
            )
            if int(x)
            not in self.class_ids
        })

        if unknown:
            raise ValueError(
                "Unexpected tracker-input class IDs: "
                f"{unknown}; expected only {self.class_ids}"
            )

        per_class = {}

        for class_id in self.class_ids:
            mask = (
                classes
                == float(class_id)
            )

            class_boxes = boxes[
                mask
            ]

            class_conf = confidences[
                mask
            ]

            high_mask = (
                class_conf
                >= EXPECTED_CONFIG[
                    "track_high_thresh"
                ]
            )

            low_mask = (
                (
                    class_conf
                    > EXPECTED_CONFIG[
                        "track_low_thresh"
                    ]
                )
                & (
                    class_conf
                    < EXPECTED_CONFIG[
                        "track_high_thresh"
                    ]
                )
            )

            below_or_equal_low = ~(
                high_mask
                | low_mask
            )

            tracker_boxes = _make_boxes(
                class_boxes,
                class_conf,
                class_id,
                orig_shape,
            )

            raw_output = (
                self.trackers[
                    class_id
                ].update(
                    tracker_boxes
                )
            )

            raw_output = np.asarray(
                raw_output,
                dtype=np.float32,
            )

            if raw_output.size == 0:
                raw_output = np.empty(
                    (0, 8),
                    dtype=np.float32,
                )
            else:
                raw_output = (
                    raw_output.reshape(
                        -1,
                        8,
                    )
                )

            if len(raw_output):
                returned_classes = (
                    raw_output[:, 6]
                )

                if not np.all(
                    returned_classes
                    == float(class_id)
                ):
                    raise RuntimeError(
                        "Class-specific ByteTrack emitted "
                        "a different class ID."
                    )

            per_class[
                class_id
            ] = FrameClassTrackingResult(
                class_id=class_id,

                input_detection_count=int(
                    len(class_boxes)
                ),

                high_confidence_count=int(
                    np.count_nonzero(
                        high_mask
                    )
                ),

                low_confidence_count=int(
                    np.count_nonzero(
                        low_mask
                    )
                ),

                below_or_equal_low_count=int(
                    np.count_nonzero(
                        below_or_equal_low
                    )
                ),

                output_boxes=raw_output[
                    :,
                    0:4,
                ].copy(),

                output_track_ids=raw_output[
                    :,
                    4,
                ].astype(
                    np.int64,
                    copy=True,
                ),

                output_confidences=raw_output[
                    :,
                    5,
                ].copy(),

                output_class_ids=raw_output[
                    :,
                    6,
                ].astype(
                    np.int64,
                    copy=True,
                ),

                output_detection_indices=raw_output[
                    :,
                    7,
                ].astype(
                    np.int64,
                    copy=True,
                ),
            )

        return FrameTrackingResult(
            per_class=per_class
        )
