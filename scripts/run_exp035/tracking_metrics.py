from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
from pathlib import Path

import numpy as np

from trackeval.datasets._base_dataset import _BaseDataset
from trackeval.metrics import HOTA, CLEAR, Identity

from src.ua_detrac.evaluator import (
    keep_predictions_outside_ignore,
)


EXPECTED_TRACKEVAL_VERSION = "1.3.0"

EXPECTED_EVALUATOR_SHA256 = (
    "F5D6EA335E0E6AD2656736484B1307A9"
    "DB6B56513B42CE1BCB09D1407AC6C57F"
)

EXPECTED_HOTA_SHA256 = (
    "EEC3A9E822435477C04EE5B82B27C7D7"
    "0977FFB94BAF838AFE54B5DB960362BB"
)

EXPECTED_CLEAR_SHA256 = (
    "35789C3CFC39825FB0905EE51B0DD0FB"
    "8F4B66FCA9FDFC7FC875FAAC1AF56C40"
)

EXPECTED_IDENTITY_SHA256 = (
    "6E0D4832AA021A326A6BB51B4C403E50"
    "BD4B409F59C18271A6C2BC9BD0DEE47C"
)

EXPECTED_BASE_DATASET_SHA256 = (
    "6A13DEAB92654E8AFCF3780346B510746"
    "60769ED6A99649611C8773EE3FEB5FF"
)


@dataclass(frozen=True)
class ClassSequenceMetrics:
    """TrackEval-ready results for one sequence and one primary class."""

    num_timesteps: int
    num_gt_dets: int
    num_tracker_dets_before_ignore: int
    num_tracker_dets_after_ignore: int
    ignored_region_suppressed: int

    num_gt_ids: int
    num_tracker_ids: int

    gt_id_map: dict[int, int]
    tracker_id_map: dict[int, int]

    hota: dict
    clear: dict
    identity: dict


def _sha256_file(
    path: Path,
) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def verify_tracking_metric_provenance() -> dict:
    """Verify frozen TrackEval and D042 scoring implementation identities."""

    import importlib.metadata as md
    import src.ua_detrac.evaluator as evaluator

    trackeval_version = md.version(
        "trackeval"
    )

    if (
        trackeval_version
        != EXPECTED_TRACKEVAL_VERSION
    ):
        raise RuntimeError(
            "TrackEval version mismatch: "
            f"expected {EXPECTED_TRACKEVAL_VERSION}, "
            f"got {trackeval_version}"
        )

    evaluator_path = Path(
        inspect.getfile(
            evaluator
        )
    )

    hota_path = Path(
        inspect.getfile(
            HOTA
        )
    )

    clear_path = Path(
        inspect.getfile(
            CLEAR
        )
    )

    identity_path = Path(
        inspect.getfile(
            Identity
        )
    )

    base_dataset_path = Path(
        inspect.getfile(
            _BaseDataset
        )
    )

    observed = {
        "evaluator":
            _sha256_file(
                evaluator_path
            ),

        "hota":
            _sha256_file(
                hota_path
            ),

        "clear":
            _sha256_file(
                clear_path
            ),

        "identity":
            _sha256_file(
                identity_path
            ),

        "base_dataset":
            _sha256_file(
                base_dataset_path
            ),
    }

    expected = {
        "evaluator":
            EXPECTED_EVALUATOR_SHA256,

        "hota":
            EXPECTED_HOTA_SHA256,

        "clear":
            EXPECTED_CLEAR_SHA256,

        "identity":
            EXPECTED_IDENTITY_SHA256,

        "base_dataset":
            EXPECTED_BASE_DATASET_SHA256,
    }

    if observed != expected:
        raise RuntimeError(
            "Tracking metric provenance mismatch: "
            f"expected={expected}, observed={observed}"
        )

    return {
        "trackeval_version":
            trackeval_version,

        "hashes":
            observed,
    }


def _normalize_boxes(
    boxes,
) -> np.ndarray:
    boxes = np.asarray(
        boxes,
        dtype=np.float32,
    )

    if boxes.size == 0:
        return np.empty(
            (0, 4),
            dtype=np.float32,
        )

    boxes = boxes.reshape(
        -1,
        4,
    )

    if not np.all(
        np.isfinite(boxes)
    ):
        raise ValueError(
            "Non-finite tracking box."
        )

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
            "Tracking metric input contains non-positive-area box."
        )

    return boxes


def _normalize_ids(
    ids,
    expected_length: int,
) -> np.ndarray:
    ids = np.asarray(
        ids,
        dtype=np.int64,
    ).reshape(-1)

    if len(ids) != expected_length:
        raise ValueError(
            "Tracking box/ID count mismatch."
        )

    return ids


def _contiguous_id_map(
    ids_by_frame: list[np.ndarray],
) -> dict[int, int]:
    unique_ids = sorted({
        int(value)
        for ids in ids_by_frame
        for value in ids.tolist()
    })

    return {
        original:
            contiguous

        for contiguous, original
        in enumerate(
            unique_ids
        )
    }


def _apply_id_map(
    ids: np.ndarray,
    mapping: dict[int, int],
) -> np.ndarray:
    if len(ids) == 0:
        return np.empty(
            (0,),
            dtype=np.int64,
        )

    return np.asarray(
        [
            mapping[
                int(value)
            ]
            for value in ids
        ],
        dtype=np.int64,
    )


def evaluate_class_sequence(
    *,
    frame_nums,
    gt_boxes_by_frame,
    gt_ids_by_frame,
    tracker_boxes_by_frame,
    tracker_ids_by_frame,
    ignored_regions,
) -> ClassSequenceMetrics:
    """Evaluate one primary class for one sequence under frozen D045."""

    verify_tracking_metric_provenance()

    frame_nums = tuple(
        int(x)
        for x in frame_nums
    )

    if len(frame_nums) != len(
        set(frame_nums)
    ):
        raise ValueError(
            "Metric frame numbers must be unique."
        )

    prepared_gt_boxes = []
    prepared_gt_ids = []

    prepared_tracker_boxes = []
    prepared_tracker_ids = []

    tracker_before_ignore = 0
    tracker_after_ignore = 0

    for frame_num in frame_nums:

        gt_boxes = _normalize_boxes(
            gt_boxes_by_frame.get(
                frame_num,
                np.empty(
                    (0, 4),
                    dtype=np.float32,
                ),
            )
        )

        gt_ids = _normalize_ids(
            gt_ids_by_frame.get(
                frame_num,
                np.empty(
                    (0,),
                    dtype=np.int64,
                ),
            ),
            len(gt_boxes),
        )

        tracker_boxes = _normalize_boxes(
            tracker_boxes_by_frame.get(
                frame_num,
                np.empty(
                    (0, 4),
                    dtype=np.float32,
                ),
            )
        )

        tracker_ids = _normalize_ids(
            tracker_ids_by_frame.get(
                frame_num,
                np.empty(
                    (0,),
                    dtype=np.int64,
                ),
            ),
            len(tracker_boxes),
        )

        tracker_before_ignore += int(
            len(
                tracker_boxes
            )
        )

        keep = (
            keep_predictions_outside_ignore(
                tracker_boxes,
                ignored_regions,
            )
        )

        tracker_boxes = (
            tracker_boxes[
                keep
            ]
        )

        tracker_ids = (
            tracker_ids[
                keep
            ]
        )

        tracker_after_ignore += int(
            len(
                tracker_boxes
            )
        )

        prepared_gt_boxes.append(
            gt_boxes
        )

        prepared_gt_ids.append(
            gt_ids
        )

        prepared_tracker_boxes.append(
            tracker_boxes
        )

        prepared_tracker_ids.append(
            tracker_ids
        )

    gt_id_map = _contiguous_id_map(
        prepared_gt_ids
    )

    tracker_id_map = _contiguous_id_map(
        prepared_tracker_ids
    )

    mapped_gt_ids = [
        _apply_id_map(
            ids,
            gt_id_map,
        )
        for ids
        in prepared_gt_ids
    ]

    mapped_tracker_ids = [
        _apply_id_map(
            ids,
            tracker_id_map,
        )
        for ids
        in prepared_tracker_ids
    ]

    similarity_scores = []

    for gt_boxes, tracker_boxes in zip(
        prepared_gt_boxes,
        prepared_tracker_boxes,
    ):
        similarity = (
            _BaseDataset
            ._calculate_box_ious(
                gt_boxes,
                tracker_boxes,
                box_format="x0y0x1y1",
                do_ioa=False,
            )
        )

        similarity_scores.append(
            np.asarray(
                similarity,
                dtype=np.float64,
            )
        )

    num_gt_dets = int(
        sum(
            len(ids)
            for ids
            in mapped_gt_ids
        )
    )

    num_tracker_dets = int(
        sum(
            len(ids)
            for ids
            in mapped_tracker_ids
        )
    )

    data = {
        "num_timesteps":
            len(frame_nums),

        "num_gt_dets":
            num_gt_dets,

        "num_tracker_dets":
            num_tracker_dets,

        "num_gt_ids":
            len(
                gt_id_map
            ),

        "num_tracker_ids":
            len(
                tracker_id_map
            ),

        "gt_ids":
            mapped_gt_ids,

        "tracker_ids":
            mapped_tracker_ids,

        "similarity_scores":
            similarity_scores,
    }

    hota_metric = HOTA()

    clear_metric = CLEAR({
        "THRESHOLD":
            0.5,

        "PRINT_CONFIG":
            False,
    })

    identity_metric = Identity({
        "THRESHOLD":
            0.5,

        "PRINT_CONFIG":
            False,
    })

    hota = hota_metric.eval_sequence(
        data
    )

    clear = clear_metric.eval_sequence(
        data
    )

    identity = (
        identity_metric.eval_sequence(
            data
        )
    )

    return ClassSequenceMetrics(
        num_timesteps=int(
            len(frame_nums)
        ),

        num_gt_dets=num_gt_dets,

        num_tracker_dets_before_ignore=int(
            tracker_before_ignore
        ),

        num_tracker_dets_after_ignore=int(
            tracker_after_ignore
        ),

        ignored_region_suppressed=int(
            tracker_before_ignore
            - tracker_after_ignore
        ),

        num_gt_ids=int(
            len(
                gt_id_map
            )
        ),

        num_tracker_ids=int(
            len(
                tracker_id_map
            )
        ),

        gt_id_map=dict(
            gt_id_map
        ),

        tracker_id_map=dict(
            tracker_id_map
        ),

        hota=hota,

        clear=clear,

        identity=identity,
    )


def combine_sequence_metric_results(
    sequence_results: dict[str, ClassSequenceMetrics],
) -> dict:
    """Use TrackEval-native sequence aggregation for one class."""

    if not sequence_results:
        raise ValueError(
            "No sequence results supplied."
        )

    hota_metric = HOTA()

    clear_metric = CLEAR({
        "THRESHOLD":
            0.5,

        "PRINT_CONFIG":
            False,
    })

    identity_metric = Identity({
        "THRESHOLD":
            0.5,

        "PRINT_CONFIG":
            False,
    })

    return {
        "HOTA":
            hota_metric.combine_sequences({
                name:
                    result.hota
                for name, result
                in sequence_results.items()
            }),

        "CLEAR":
            clear_metric.combine_sequences({
                name:
                    result.clear
                for name, result
                in sequence_results.items()
            }),

        "Identity":
            identity_metric.combine_sequences({
                name:
                    result.identity
                for name, result
                in sequence_results.items()
            }),
    }


def combine_classes_detection_averaged(
    per_class_aggregates: dict[str, dict],
) -> dict:
    """Use TrackEval detection-averaged car+bus class aggregation."""

    if not per_class_aggregates:
        raise ValueError(
            "No class aggregates supplied."
        )

    hota_metric = HOTA()

    clear_metric = CLEAR({
        "THRESHOLD":
            0.5,

        "PRINT_CONFIG":
            False,
    })

    identity_metric = Identity({
        "THRESHOLD":
            0.5,

        "PRINT_CONFIG":
            False,
    })

    return {
        "HOTA":
            hota_metric.combine_classes_det_averaged({
                class_name:
                    result["HOTA"]
                for class_name, result
                in per_class_aggregates.items()
            }),

        "CLEAR":
            clear_metric.combine_classes_det_averaged({
                class_name:
                    result["CLEAR"]
                for class_name, result
                in per_class_aggregates.items()
            }),

        "Identity":
            identity_metric.combine_classes_det_averaged({
                class_name:
                    result["Identity"]
                for class_name, result
                in per_class_aggregates.items()
            }),
    }
