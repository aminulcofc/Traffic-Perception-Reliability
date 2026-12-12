from pathlib import Path
import csv
import hashlib
import json
import math

import numpy as np

from src.ua_detrac.annotations import (
    PRIMARY_CLASSES,
    parse_sequence_xml,
)
from src.ua_detrac.evaluator import (
    evaluate_frame_predictions,
)

ROOT = Path(".").resolve()

EXP040_ROOT = (
    ROOT
    / "experiments"
    / "milestone_3A_ctta"
    / "development"
    / "EXP-040"
)

DEV_ROOT = (
    ROOT
    / "experiments"
    / "milestone_3A_ctta"
    / "development"
)

OUT_ROOT = (
    ROOT
    / "experiments"
    / "milestone_3B_update_quality"
    / "analysis"
    / "M3B-A"
)

DATA_ROOT = Path(
    r"C:\Users\aminu\traffic-ctta-data\UA-DETRAC\working"
)

SPLIT_SEED = "M3B-A-SEQUENCE-SPLIT-v1"
DISCOVERY_COUNT = 40
VALIDATION_COUNT = 20


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)
    return h.hexdigest().upper()


def find_source_control():
    candidates = sorted(
        p
        for p in DEV_ROOT.iterdir()
        if (
            p.is_dir()
            and p.name.startswith("EXP-036C_")
            and (
                p
                / "sequence_results"
            ).is_dir()
        )
    )

    if len(candidates) != 1:
        raise RuntimeError(
            "Expected exactly one EXP-036C "
            "source-only control directory, got: "
            + repr(
                [str(p) for p in candidates]
            )
        )

    return candidates[0]


def build_xml_index():
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(
            f"UA-DETRAC working root missing: "
            f"{DATA_ROOT}"
        )

    index = {}

    for path in DATA_ROOT.rglob("MVI_*.xml"):
        name = path.stem

        if name in index:
            raise RuntimeError(
                "Duplicate XML sequence found for "
                f"{name}: "
                f"{index[name]} and {path}"
            )

        index[name] = path

    if not index:
        raise RuntimeError(
            "No UA-DETRAC MVI_*.xml files found "
            f"under {DATA_ROOT}"
        )

    return index


def load_tracker_by_frame(path):
    by_frame = {}

    with np.load(
        path,
        allow_pickle=False,
    ) as z:

        for class_name in (
            "car",
            "bus",
        ):
            frame_nums = np.asarray(
                z[
                    f"{class_name}_frame_nums"
                ]
            ).reshape(-1)

            boxes = np.asarray(
                z[
                    f"{class_name}_boxes"
                ],
                dtype=np.float32,
            ).reshape(-1, 4)

            confidences = np.asarray(
                z[
                    f"{class_name}_confidences"
                ],
                dtype=np.float32,
            ).reshape(-1)

            if not (
                len(frame_nums)
                == len(boxes)
                == len(confidences)
            ):
                raise RuntimeError(
                    f"Tracking payload length mismatch "
                    f"in {path} for {class_name}"
                )

            class_id = float(
                PRIMARY_CLASSES[class_name]
            )

            for i in range(
                len(frame_nums)
            ):
                frame_num = int(
                    frame_nums[i]
                )

                record = by_frame.setdefault(
                    frame_num,
                    {
                        "boxes": [],
                        "confidences": [],
                        "classes": [],
                    },
                )

                record["boxes"].append(
                    boxes[i]
                )

                record["confidences"].append(
                    float(
                        confidences[i]
                    )
                )

                record["classes"].append(
                    class_id
                )

    output = {}

    for frame_num, record in by_frame.items():

        output[frame_num] = {
            "boxes":
                np.asarray(
                    record["boxes"],
                    dtype=np.float32,
                ).reshape(-1, 4),

            "confidences":
                np.asarray(
                    record["confidences"],
                    dtype=np.float32,
                ).reshape(-1),

            "classes":
                np.asarray(
                    record["classes"],
                    dtype=np.float32,
                ).reshape(-1),
        }

    return output


def empty_predictions():
    return {
        "boxes":
            np.empty(
                (0, 4),
                dtype=np.float32,
            ),

        "confidences":
            np.empty(
                (0,),
                dtype=np.float32,
            ),

        "classes":
            np.empty(
                (0,),
                dtype=np.float32,
            ),
    }


def frame_gt_map(annotations):
    output = {
        int(frame_num): []
        for frame_num
        in annotations.xml_present_frames
    }

    for gt in (
        annotations.primary_ground_truth
    ):
        output[int(gt.frame_num)].append(
            gt
        )

    return output


def evaluate_frame(
    annotations,
    gt_map,
    predictions_by_frame,
    frame_num,
):
    gt = gt_map.get(
        int(frame_num),
        [],
    )

    gt_boxes = np.asarray(
        [
            x.box
            for x in gt
        ],
        dtype=np.float32,
    ).reshape(-1, 4)

    gt_classes = np.asarray(
        [
            x.class_id
            for x in gt
        ],
        dtype=np.float32,
    ).reshape(-1)

    pred = predictions_by_frame.get(
        int(frame_num),
        empty_predictions(),
    )

    result = evaluate_frame_predictions(
        pred["boxes"],
        pred["confidences"],
        pred["classes"],
        gt_boxes,
        gt_classes,
        annotations.ignored_regions,
    )

    correct = np.asarray(
        result["correct"],
        dtype=bool,
    )

    if (
        correct.ndim != 2
        or correct.shape[1] < 1
    ):
        raise RuntimeError(
            "Unexpected correct-array shape: "
            f"{correct.shape}"
        )

    # Frozen D042 evaluator uses the standard
    # 0.50:0.95 IoU vector; column zero is IoU 0.50.
    tp50 = int(
        correct[:, 0].sum()
    )

    pred_count = int(
        len(
            result["pred_classes"]
        )
    )

    gt_count = int(
        len(
            result["target_classes"]
        )
    )

    fp50 = int(
        pred_count - tp50
    )

    fn50 = int(
        gt_count - tp50
    )

    precision50 = (
        float(
            tp50
            / (
                tp50
                + fp50
            )
        )
        if (
            tp50
            + fp50
        ) > 0
        else 0.0
    )

    recall50 = (
        float(
            tp50
            / (
                tp50
                + fn50
            )
        )
        if (
            tp50
            + fn50
        ) > 0
        else 0.0
    )

    denom = (
        2 * tp50
        + fp50
        + fn50
    )

    f1_50 = (
        float(
            (2 * tp50)
            / denom
        )
        if denom > 0
        else float("nan")
    )

    return {
        "tp50": tp50,
        "fp50": fp50,
        "fn50": fn50,
        "precision50":
            precision50,
        "recall50":
            recall50,
        "f1_50":
            f1_50,
        "gt_count":
            gt_count,
        "pred_count":
            pred_count,
    }


def finite_or_none(value):
    if value is None:
        return None

    value = float(value)

    if not math.isfinite(value):
        return None

    return value


def diagnostic_features(record):

    m2_norm = finite_or_none(
        record.get(
            "m2_gradient_norm"
        )
    )

    temporal_norm = finite_or_none(
        record.get(
            "temporal_gradient_norm"
        )
    )

    dot = finite_or_none(
        record.get(
            "pre_projection_dot"
        )
    )

    cosine = None
    norm_ratio = None

    if (
        m2_norm is not None
        and temporal_norm is not None
        and dot is not None
        and m2_norm > 0.0
        and temporal_norm > 0.0
    ):
        cosine = float(
            dot
            / (
                m2_norm
                * temporal_norm
            )
        )

        cosine = max(
            -1.0,
            min(
                1.0,
                cosine,
            ),
        )

        norm_ratio = float(
            temporal_norm
            / m2_norm
        )

    return {
        "reliability":
            finite_or_none(
                record.get(
                    "reliability"
                )
            ),

        "strict_t1_pair_count":
            int(
                record.get(
                    "strict_t1_pair_count",
                    0,
                )
            ),

        "m2_loss":
            finite_or_none(
                record.get(
                    "m2_loss"
                )
            ),

        "temporal_loss":
            finite_or_none(
                record.get(
                    "temporal_loss"
                )
            ),

        "gradient_cosine":
            cosine,

        "temporal_m2_norm_ratio":
            norm_ratio,

        "pre_projection_dot":
            dot,

        "m2_gradient_norm":
            m2_norm,

        "temporal_gradient_norm":
            temporal_norm,

        "projection_applied":
            bool(
                record.get(
                    "projection_applied",
                    False,
                )
            ),

        "norm_bound_applied":
            bool(
                record.get(
                    "norm_bound_applied",
                    False,
                )
            ),

        "temporal_objective_active":
            bool(
                record.get(
                    "temporal_objective_active",
                    False,
                )
            ),
    }


control_root = find_source_control()

exp040_seq_root = (
    EXP040_ROOT
    / "sequence_results"
)

control_seq_root = (
    control_root
    / "sequence_results"
)

diagnostic_paths = sorted(
    exp040_seq_root.glob(
        "*.diagnostic.json"
    )
)

sequence_names = [
    p.name.replace(
        ".diagnostic.json",
        "",
    )
    for p in diagnostic_paths
]

if len(sequence_names) != 60:
    raise RuntimeError(
        "Expected 60 EXP-040 diagnostic sequences, "
        f"got {len(sequence_names)}"
    )

if len(
    set(sequence_names)
) != len(sequence_names):
    raise RuntimeError(
        "Duplicate sequence names."
    )


# --------------------------------------------------------
# Outcome-independent sequence split.
# This happens before any GT outcome is evaluated.
# --------------------------------------------------------

split_order = sorted(
    sequence_names,
    key=lambda name:
        hashlib.sha256(
            (
                SPLIT_SEED
                + "|"
                + name
            ).encode(
                "utf-8"
            )
        ).hexdigest(),
)

discovery_sequences = set(
    split_order[
        :DISCOVERY_COUNT
    ]
)

validation_sequences = set(
    split_order[
        DISCOVERY_COUNT:
    ]
)

if (
    len(discovery_sequences)
    != DISCOVERY_COUNT
    or len(validation_sequences)
    != VALIDATION_COUNT
):
    raise RuntimeError(
        "Unexpected split sizes."
    )


protocol = {
    "phase":
        "M3B-A",

    "status":
        "PROTOCOL_FROZEN_BEFORE_OUTCOME_ANALYSIS",

    "purpose":
        (
            "Test whether causal pre-update evidence "
            "predicts next-frame perception quality."
        ),

    "exp040_role":
        "frozen adaptive diagnostic run",

    "matched_control":
        control_root.name,

    "split_seed":
        SPLIT_SEED,

    "sequence_split":
        {
            "discovery_count":
                DISCOVERY_COUNT,

            "validation_count":
                VALIDATION_COUNT,

            "rule":
                (
                    "SHA256(split_seed|sequence_name), "
                    "ascending; first 40 discovery, "
                    "remaining 20 validation."
                ),
        },

    "primary_analysis_population":
        (
            "EXP-040 optimizer-step frames with "
            "temporal_objective_active=True and a "
            "next chronological frame that is "
            "XML-present."
        ),

    "primary_future_horizon":
        "next chronological frame only",

    "primary_outcome":
        (
            "delta_f1_50_vs_source = "
            "EXP040 tracked-perception F1@0.50 "
            "at next frame minus matched source-only "
            "tracked-perception F1@0.50 at same frame"
        ),

    "supporting_outcomes": [
        "TP@0.50",
        "FP@0.50",
        "FN@0.50",
        "precision@0.50",
        "recall@0.50",
        "absolute EXP040 F1@0.50",
        "absolute source-control F1@0.50",
    ],

    "fixed_candidate_predictors": [
        "reliability",
        "strict_t1_pair_count",
        "temporal_loss",
        "gradient_cosine",
        "temporal_m2_norm_ratio",
    ],

    "analysis_safeguards": [
        (
            "No held-out UA-DETRAC Test access."
        ),
        (
            "No target-label threshold tuning."
        ),
        (
            "Validation sequences are not used "
            "to choose the prospective mechanism."
        ),
        (
            "No EXP-040 or EXP-036C artifact "
            "is modified."
        ),
        (
            "Frames are not treated as "
            "independent replicates; sequence "
            "is the blocking unit."
        ),
    ],
}

OUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

protocol_path = (
    OUT_ROOT
    / "m3b_a_protocol.json"
)

protocol_path.write_text(
    json.dumps(
        protocol,
        indent=2,
    ),
    encoding="utf-8",
)


split_path = (
    OUT_ROOT
    / "sequence_split.csv"
)

with split_path.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "sequence_name",
        "split",
        "split_hash",
    ])

    for name in split_order:

        split_name = (
            "discovery"
            if name
            in discovery_sequences
            else "validation"
        )

        digest = hashlib.sha256(
            (
                SPLIT_SEED
                + "|"
                + name
            ).encode(
                "utf-8"
            )
        ).hexdigest()

        writer.writerow([
            name,
            split_name,
            digest,
        ])


xml_index = build_xml_index()

rows = []

missing_control = []
missing_xml = []

for sequence_name in sequence_names:

    diag_path = (
        exp040_seq_root
        / f"{sequence_name}.diagnostic.json"
    )

    adaptive_tracking_path = (
        exp040_seq_root
        / f"{sequence_name}.tracking.npz"
    )

    control_tracking_path = (
        control_seq_root
        / f"{sequence_name}.tracking.npz"
    )

    if not control_tracking_path.is_file():
        missing_control.append(
            str(
                control_tracking_path
            )
        )
        continue

    xml_path = xml_index.get(
        sequence_name
    )

    if xml_path is None:
        missing_xml.append(
            sequence_name
        )
        continue

    with diag_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        diagnostics = json.load(f)

    annotations = parse_sequence_xml(
        xml_path
    )

    gt_map = frame_gt_map(
        annotations
    )

    eligible_gt_frames = set(
        int(x)
        for x
        in annotations.xml_present_frames
    )

    adaptive_by_frame = (
        load_tracker_by_frame(
            adaptive_tracking_path
        )
    )

    source_by_frame = (
        load_tracker_by_frame(
            control_tracking_path
        )
    )

    for index, record in enumerate(
        diagnostics
    ):

        if not bool(
            record.get(
                "optimizer_step",
                False,
            )
        ):
            continue

        if index + 1 >= len(
            diagnostics
        ):
            continue

        next_record = diagnostics[
            index + 1
        ]

        frame_t = int(
            record["frame_num"]
        )

        next_frame = int(
            next_record["frame_num"]
        )

        if next_frame not in (
            eligible_gt_frames
        ):
            continue

        adaptive_metrics = (
            evaluate_frame(
                annotations,
                gt_map,
                adaptive_by_frame,
                next_frame,
            )
        )

        source_metrics = (
            evaluate_frame(
                annotations,
                gt_map,
                source_by_frame,
                next_frame,
            )
        )

        features = (
            diagnostic_features(
                record
            )
        )

        adaptive_f1 = (
            adaptive_metrics[
                "f1_50"
            ]
        )

        source_f1 = (
            source_metrics[
                "f1_50"
            ]
        )

        delta_f1 = (
            float(
                adaptive_f1
                - source_f1
            )
            if (
                math.isfinite(
                    adaptive_f1
                )
                and math.isfinite(
                    source_f1
                )
            )
            else None
        )

        row = {
            "sequence_name":
                sequence_name,

            "split":
                (
                    "discovery"
                    if sequence_name
                    in discovery_sequences
                    else "validation"
                ),

            "sequence_local_ordinal_t":
                int(
                    record[
                        "sequence_local_ordinal"
                    ]
                ),

            "frame_t":
                frame_t,

            "next_frame":
                next_frame,

            "frame_gap":
                int(
                    next_frame
                    - frame_t
                ),

            "accepted":
                bool(
                    record.get(
                        "accepted",
                        False,
                    )
                ),

            "optimizer_step":
                True,

            **features,

            "adaptive_tp50":
                adaptive_metrics[
                    "tp50"
                ],

            "adaptive_fp50":
                adaptive_metrics[
                    "fp50"
                ],

            "adaptive_fn50":
                adaptive_metrics[
                    "fn50"
                ],

            "adaptive_precision50":
                adaptive_metrics[
                    "precision50"
                ],

            "adaptive_recall50":
                adaptive_metrics[
                    "recall50"
                ],

            "adaptive_f1_50":
                adaptive_f1,

            "adaptive_gt_count":
                adaptive_metrics[
                    "gt_count"
                ],

            "adaptive_pred_count":
                adaptive_metrics[
                    "pred_count"
                ],

            "source_tp50":
                source_metrics[
                    "tp50"
                ],

            "source_fp50":
                source_metrics[
                    "fp50"
                ],

            "source_fn50":
                source_metrics[
                    "fn50"
                ],

            "source_precision50":
                source_metrics[
                    "precision50"
                ],

            "source_recall50":
                source_metrics[
                    "recall50"
                ],

            "source_f1_50":
                source_f1,

            "source_gt_count":
                source_metrics[
                    "gt_count"
                ],

            "source_pred_count":
                source_metrics[
                    "pred_count"
                ],

            "delta_f1_50_vs_source":
                delta_f1,
        }

        rows.append(
            row
        )


if missing_control:
    raise RuntimeError(
        "Missing source-control tracking files:\n"
        + "\n".join(
            missing_control
        )
    )

if missing_xml:
    raise RuntimeError(
        "Missing XML files for sequences: "
        + repr(
            missing_xml
        )
    )

if not rows:
    raise RuntimeError(
        "No M3B-A outcome rows were created."
    )


csv_path = (
    OUT_ROOT
    / "frame_aligned_outcomes.csv"
)

fieldnames = list(
    rows[0].keys()
)

with csv_path.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames,
    )

    writer.writeheader()
    writer.writerows(
        rows
    )


def count_where(predicate):
    return sum(
        1
        for row in rows
        if predicate(row)
    )


summary = {
    "status":
        "M3B_A_DATASET_BUILT",

    "row_count":
        len(rows),

    "sequence_count":
        len(
            set(
                row[
                    "sequence_name"
                ]
                for row in rows
            )
        ),

    "discovery_rows":
        count_where(
            lambda r:
                r["split"]
                == "discovery"
        ),

    "validation_rows":
        count_where(
            lambda r:
                r["split"]
                == "validation"
        ),

    "temporal_active_rows":
        count_where(
            lambda r:
                r[
                    "temporal_objective_active"
                ]
        ),

    "temporal_active_discovery_rows":
        count_where(
            lambda r:
                (
                    r["split"]
                    == "discovery"
                    and r[
                        "temporal_objective_active"
                    ]
                )
        ),

    "temporal_active_validation_rows":
        count_where(
            lambda r:
                (
                    r["split"]
                    == "validation"
                    and r[
                        "temporal_objective_active"
                    ]
                )
        ),

    "frame_gap_counts":
        {
            str(gap):
                count_where(
                    lambda r, gap=gap:
                        r[
                            "frame_gap"
                        ]
                        == gap
                )
            for gap in sorted(
                set(
                    row[
                        "frame_gap"
                    ]
                    for row in rows
                )
            )
        },

    "artifacts": {
        "protocol":
            str(
                protocol_path
            ),

        "split":
            str(
                split_path
            ),

        "dataset":
            str(
                csv_path
            ),
    },

    "provenance": {
        "exp040_final_metrics_sha256":
            sha256_file(
                EXP040_ROOT
                / "final_metrics.json"
            ),

        "exp040_run_metadata_sha256":
            sha256_file(
                EXP040_ROOT
                / "run_metadata.json"
            ),

        "protocol_sha256":
            sha256_file(
                protocol_path
            ),

        "split_sha256":
            sha256_file(
                split_path
            ),

        "dataset_sha256":
            sha256_file(
                csv_path
            ),
    },
}


summary_path = (
    OUT_ROOT
    / "dataset_summary.json"
)

summary_path.write_text(
    json.dumps(
        summary,
        indent=2,
    ),
    encoding="utf-8",
)


print("=" * 78)
print("M3B-A CAUSAL OUTCOME DATASET")
print("=" * 78)

print(
    "EXP-040:",
    EXP040_ROOT,
)

print(
    "source control:",
    control_root,
)

print(
    "sequences:",
    summary[
        "sequence_count"
    ],
)

print(
    "rows:",
    summary[
        "row_count"
    ],
)

print(
    "discovery rows:",
    summary[
        "discovery_rows"
    ],
)

print(
    "validation rows:",
    summary[
        "validation_rows"
    ],
)

print(
    "temporal-active rows:",
    summary[
        "temporal_active_rows"
    ],
)

print(
    "temporal-active discovery:",
    summary[
        "temporal_active_discovery_rows"
    ],
)

print(
    "temporal-active validation:",
    summary[
        "temporal_active_validation_rows"
    ],
)

print(
    "frame-gap counts:",
    summary[
        "frame_gap_counts"
    ],
)

print()
print(
    "protocol SHA256:",
    summary[
        "provenance"
    ][
        "protocol_sha256"
    ],
)

print(
    "split SHA256:",
    summary[
        "provenance"
    ][
        "split_sha256"
    ],
)

print(
    "dataset SHA256:",
    summary[
        "provenance"
    ][
        "dataset_sha256"
    ],
)

print()
print("Artifacts:")
print(protocol_path)
print(split_path)
print(csv_path)
print(summary_path)

print()
print(
    "M3B-A DATASET BUILD COMPLETE"
)
