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

M3B_ROOT = (
    ROOT
    / "experiments"
    / "milestone_3B_update_quality"
    / "analysis"
    / "M3B-A"
)

DATA_ROOT = Path(
    r"C:\Users\aminu\traffic-ctta-data\UA-DETRAC\working"
)

V1_PROTOCOL = (
    M3B_ROOT
    / "m3b_a_protocol.json"
)

V1_SPLIT = (
    M3B_ROOT
    / "sequence_split.csv"
)

V1_DATASET = (
    M3B_ROOT
    / "frame_aligned_outcomes.csv"
)

AUDIT_PATH = (
    M3B_ROOT
    / "m3b_a_outcome_eligibility_audit.json"
)


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(
            lambda: f.read(
                1024 * 1024
            ),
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
            and p.name.startswith(
                "EXP-036C_"
            )
            and (
                p
                / "sequence_results"
            ).is_dir()
        )
    )

    if len(candidates) != 1:
        raise RuntimeError(
            "Expected exactly one "
            "EXP-036C control; got "
            + repr(
                [
                    str(p)
                    for p in candidates
                ]
            )
        )

    return candidates[0]


def build_xml_index():
    index = {}

    for path in DATA_ROOT.rglob(
        "MVI_*.xml"
    ):
        if path.stem in index:
            raise RuntimeError(
                f"Duplicate XML: "
                f"{path.stem}"
            )

        index[path.stem] = path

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

            frames = np.asarray(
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
                len(frames)
                == len(boxes)
                == len(confidences)
            ):
                raise RuntimeError(
                    f"Payload mismatch: "
                    f"{path}, {class_name}"
                )

            class_id = float(
                PRIMARY_CLASSES[
                    class_name
                ]
            )

            for i in range(
                len(frames)
            ):
                frame_num = int(
                    frames[i]
                )

                r = by_frame.setdefault(
                    frame_num,
                    {
                        "boxes": [],
                        "confidences": [],
                        "classes": [],
                    },
                )

                r["boxes"].append(
                    boxes[i]
                )

                r[
                    "confidences"
                ].append(
                    float(
                        confidences[i]
                    )
                )

                r["classes"].append(
                    class_id
                )

    output = {}

    for frame_num, r in (
        by_frame.items()
    ):
        output[
            frame_num
        ] = {
            "boxes":
                np.asarray(
                    r["boxes"],
                    dtype=np.float32,
                ).reshape(-1, 4),

            "confidences":
                np.asarray(
                    r["confidences"],
                    dtype=np.float32,
                ).reshape(-1),

            "classes":
                np.asarray(
                    r["classes"],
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


def build_gt_map(annotations):
    gt_map = {
        int(frame_num): []
        for frame_num
        in annotations.xml_present_frames
    }

    for gt in (
        annotations.primary_ground_truth
    ):
        gt_map[
            int(gt.frame_num)
        ].append(gt)

    return gt_map


def evaluate_frame(
    annotations,
    gt_map,
    pred_map,
    frame_num,
):
    frame_num = int(frame_num)

    gt = gt_map.get(
        frame_num,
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

    pred = pred_map.get(
        frame_num,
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
            f"Unexpected correct shape "
            f"{correct.shape}"
        )

    tp = int(
        correct[:, 0].sum()
    )

    pred_count = int(
        len(
            result[
                "pred_classes"
            ]
        )
    )

    gt_count = int(
        len(
            result[
                "target_classes"
            ]
        )
    )

    fp = int(
        pred_count - tp
    )

    fn = int(
        gt_count - tp
    )

    precision = (
        float(
            tp
            / (
                tp + fp
            )
        )
        if (
            tp + fp
        ) > 0
        else 0.0
    )

    recall = (
        float(
            tp
            / (
                tp + fn
            )
        )
        if (
            tp + fn
        ) > 0
        else 0.0
    )

    denom = (
        2 * tp
        + fp
        + fn
    )

    f1 = (
        float(
            2 * tp
            / denom
        )
        if denom > 0
        else float("nan")
    )

    return {
        "tp50": tp,
        "fp50": fp,
        "fn50": fn,
        "precision50":
            precision,
        "recall50":
            recall,
        "f1_50":
            f1,
        "gt_count":
            gt_count,
        "pred_count":
            pred_count,
    }


def finite_or_none(value):
    if value is None:
        return None

    value = float(value)

    if not math.isfinite(
        value
    ):
        return None

    return value


def diagnostic_features(record):
    m2_norm = finite_or_none(
        record.get(
            "m2_gradient_norm"
        )
    )

    temporal_norm = (
        finite_or_none(
            record.get(
                "temporal_gradient_norm"
            )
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
        and temporal_norm
        is not None
        and dot is not None
        and m2_norm > 0
        and temporal_norm > 0
    ):
        cosine = (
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
                float(cosine),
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


# ------------------------------------------------------------
# Verify frozen V1 artifacts still exist unchanged.
# ------------------------------------------------------------

for required in (
    V1_PROTOCOL,
    V1_SPLIT,
    V1_DATASET,
    AUDIT_PATH,
):
    if not required.is_file():
        raise FileNotFoundError(
            required
        )


# ------------------------------------------------------------
# Load frozen sequence split.
# ------------------------------------------------------------

with V1_SPLIT.open(
    "r",
    encoding="utf-8",
    newline="",
) as f:
    split_rows = list(
        csv.DictReader(f)
    )

split_map = {
    row["sequence_name"]:
        row["split"]
    for row in split_rows
}

if len(split_map) != 60:
    raise RuntimeError(
        f"Frozen split should contain "
        f"60 sequences, got "
        f"{len(split_map)}"
    )


control_root = (
    find_source_control()
)

exp_seq_root = (
    EXP040_ROOT
    / "sequence_results"
)

control_seq_root = (
    control_root
    / "sequence_results"
)

xml_index = build_xml_index()

rows = []


# ------------------------------------------------------------
# Build V2:
# only temporal-active optimizer-step frames,
# and GT must exist for both t and t+1.
# ------------------------------------------------------------

for sequence_name in sorted(
    split_map
):

    diag_path = (
        exp_seq_root
        / f"{sequence_name}.diagnostic.json"
    )

    with diag_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        diagnostics = json.load(f)

    xml_path = xml_index.get(
        sequence_name
    )

    if xml_path is None:
        raise RuntimeError(
            f"No XML: "
            f"{sequence_name}"
        )

    annotations = (
        parse_sequence_xml(
            xml_path
        )
    )

    eligible_frames = set(
        int(x)
        for x
        in annotations.xml_present_frames
    )

    gt_map = build_gt_map(
        annotations
    )

    adaptive_map = (
        load_tracker_by_frame(
            exp_seq_root
            / (
                f"{sequence_name}"
                ".tracking.npz"
            )
        )
    )

    source_map = (
        load_tracker_by_frame(
            control_seq_root
            / (
                f"{sequence_name}"
                ".tracking.npz"
            )
        )
    )

    for i, record in enumerate(
        diagnostics
    ):

        if not bool(
            record.get(
                "optimizer_step",
                False,
            )
        ):
            continue

        if not bool(
            record.get(
                "temporal_objective_active",
                False,
            )
        ):
            continue

        if i + 1 >= len(
            diagnostics
        ):
            continue

        next_record = diagnostics[
            i + 1
        ]

        frame_t = int(
            record["frame_num"]
        )

        frame_next = int(
            next_record[
                "frame_num"
            ]
        )

        if (
            frame_t
            not in eligible_frames
            or frame_next
            not in eligible_frames
        ):
            continue

        if (
            frame_next
            - frame_t
            != 1
        ):
            raise RuntimeError(
                "Non-consecutive "
                f"eligible pair: "
                f"{sequence_name}, "
                f"{frame_t}->{frame_next}"
            )

        a_t = evaluate_frame(
            annotations,
            gt_map,
            adaptive_map,
            frame_t,
        )

        s_t = evaluate_frame(
            annotations,
            gt_map,
            source_map,
            frame_t,
        )

        a_next = evaluate_frame(
            annotations,
            gt_map,
            adaptive_map,
            frame_next,
        )

        s_next = evaluate_frame(
            annotations,
            gt_map,
            source_map,
            frame_next,
        )

        values = (
            a_t["f1_50"],
            s_t["f1_50"],
            a_next["f1_50"],
            s_next["f1_50"],
        )

        if not all(
            math.isfinite(x)
            for x in values
        ):
            utility = None
        else:
            pre_gap = (
                a_t["f1_50"]
                - s_t["f1_50"]
            )

            post_gap = (
                a_next["f1_50"]
                - s_next["f1_50"]
            )

            utility = float(
                post_gap
                - pre_gap
            )

        features = (
            diagnostic_features(
                record
            )
        )

        row = {
            "sequence_name":
                sequence_name,

            "split":
                split_map[
                    sequence_name
                ],

            "sequence_local_ordinal_t":
                int(
                    record[
                        "sequence_local_ordinal"
                    ]
                ),

            "frame_t":
                frame_t,

            "frame_next":
                frame_next,

            "frame_gap":
                frame_next
                - frame_t,

            **features,

            "adaptive_t_tp50":
                a_t["tp50"],

            "adaptive_t_fp50":
                a_t["fp50"],

            "adaptive_t_fn50":
                a_t["fn50"],

            "adaptive_t_f1_50":
                a_t["f1_50"],

            "source_t_tp50":
                s_t["tp50"],

            "source_t_fp50":
                s_t["fp50"],

            "source_t_fn50":
                s_t["fn50"],

            "source_t_f1_50":
                s_t["f1_50"],

            "adaptive_next_tp50":
                a_next["tp50"],

            "adaptive_next_fp50":
                a_next["fp50"],

            "adaptive_next_fn50":
                a_next["fn50"],

            "adaptive_next_f1_50":
                a_next["f1_50"],

            "source_next_tp50":
                s_next["tp50"],

            "source_next_fp50":
                s_next["fp50"],

            "source_next_fn50":
                s_next["fn50"],

            "source_next_f1_50":
                s_next["f1_50"],

            "adaptive_pre_to_post_change":
                (
                    float(
                        a_next[
                            "f1_50"
                        ]
                        - a_t[
                            "f1_50"
                        ]
                    )
                    if (
                        math.isfinite(
                            a_t[
                                "f1_50"
                            ]
                        )
                        and math.isfinite(
                            a_next[
                                "f1_50"
                            ]
                        )
                    )
                    else None
                ),

            "source_pre_to_post_change":
                (
                    float(
                        s_next[
                            "f1_50"
                        ]
                        - s_t[
                            "f1_50"
                        ]
                    )
                    if (
                        math.isfinite(
                            s_t[
                                "f1_50"
                            ]
                        )
                        and math.isfinite(
                            s_next[
                                "f1_50"
                            ]
                        )
                    )
                    else None
                ),

            "pre_adaptive_minus_source_f1":
                (
                    float(
                        a_t[
                            "f1_50"
                        ]
                        - s_t[
                            "f1_50"
                        ]
                    )
                    if (
                        math.isfinite(
                            a_t[
                                "f1_50"
                            ]
                        )
                        and math.isfinite(
                            s_t[
                                "f1_50"
                            ]
                        )
                    )
                    else None
                ),

            "post_adaptive_minus_source_f1":
                (
                    float(
                        a_next[
                            "f1_50"
                        ]
                        - s_next[
                            "f1_50"
                        ]
                    )
                    if (
                        math.isfinite(
                            a_next[
                                "f1_50"
                            ]
                        )
                        and math.isfinite(
                            s_next[
                                "f1_50"
                            ]
                        )
                    )
                    else None
                ),

            "matched_delta_f1_utility":
                utility,

            "utility_positive":
                (
                    int(
                        utility > 0
                    )
                    if utility
                    is not None
                    else None
                ),

            "utility_negative":
                (
                    int(
                        utility < 0
                    )
                    if utility
                    is not None
                    else None
                ),
        }

        rows.append(
            row
        )


if not rows:
    raise RuntimeError(
        "No V2 rows created."
    )


# ------------------------------------------------------------
# Save V2 without modifying V1.
# ------------------------------------------------------------

protocol_v2 = {
    "phase":
        "M3B-A",

    "version":
        "V2",

    "status":
        "PROTOCOL_FROZEN_BEFORE_PREDICTIVE_ANALYSIS",

    "sequence_split":
        "unchanged from V1",

    "population":
        (
            "Temporal-active EXP-040 "
            "optimizer steps with XML GT "
            "at both frame t and t+1."
        ),

    "future_horizon":
        "exactly t+1",

    "primary_observational_outcome":
        (
            "matched_delta_f1_utility = "
            "(EXP040_F1(t+1)-SOURCE_F1(t+1)) "
            "- "
            "(EXP040_F1(t)-SOURCE_F1(t))"
        ),

    "interpretation":
        (
            "Positive value means the adaptive "
            "model's relative F1 advantage over "
            "source improved from pre-update "
            "frame t to the next frame. "
            "This is an observational utility proxy, "
            "not causal proof."
        ),

    "fixed_predictors": [
        "reliability",
        "strict_t1_pair_count",
        "temporal_loss",
        "gradient_cosine",
        "temporal_m2_norm_ratio",
    ],

    "discovery_rule":
        (
            "Only discovery sequences may be used "
            "to select/formulate the prospective "
            "M3B mechanism."
        ),

    "validation_rule":
        (
            "Validation sequences remain untouched "
            "during mechanism selection."
        ),

    "threshold_rule":
        (
            "No target-label threshold sweep or "
            "final-metric optimization permitted."
        ),

    "intervention_rule":
        (
            "Retrospective relationships may motivate "
            "EXP-041 but cannot establish causal benefit."
        ),

    "v1_artifact_hashes": {
        "protocol":
            sha256_file(
                V1_PROTOCOL
            ),

        "split":
            sha256_file(
                V1_SPLIT
            ),

        "dataset":
            sha256_file(
                V1_DATASET
            ),

        "eligibility_audit":
            sha256_file(
                AUDIT_PATH
            ),
    },
}


protocol_v2_path = (
    M3B_ROOT
    / "m3b_a_protocol_v2.json"
)

protocol_v2_path.write_text(
    json.dumps(
        protocol_v2,
        indent=2,
    ),
    encoding="utf-8",
)


dataset_v2_path = (
    M3B_ROOT
    / "frame_aligned_outcomes_v2.csv"
)

with dataset_v2_path.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        rows
    )


valid_rows = [
    r
    for r in rows
    if r[
        "matched_delta_f1_utility"
    ] is not None
]

discovery_valid = [
    r
    for r in valid_rows
    if r["split"]
    == "discovery"
]

validation_valid = [
    r
    for r in valid_rows
    if r["split"]
    == "validation"
]


summary = {
    "status":
        "M3B_A_V2_DATASET_BUILT",

    "total_rows":
        len(rows),

    "valid_utility_rows":
        len(valid_rows),

    "discovery_rows":
        len(
            [
                r
                for r in rows
                if r["split"]
                == "discovery"
            ]
        ),

    "validation_rows":
        len(
            [
                r
                for r in rows
                if r["split"]
                == "validation"
            ]
        ),

    "discovery_valid_utility_rows":
        len(
            discovery_valid
        ),

    "validation_valid_utility_rows":
        len(
            validation_valid
        ),

    "contributing_sequences":
        len(
            set(
                r["sequence_name"]
                for r in rows
            )
        ),

    "discovery_contributing_sequences":
        len(
            set(
                r["sequence_name"]
                for r in rows
                if r["split"]
                == "discovery"
            )
        ),

    "validation_contributing_sequences":
        len(
            set(
                r["sequence_name"]
                for r in rows
                if r["split"]
                == "validation"
            )
        ),

    "frame_gap_counts": {
        str(g):
            sum(
                1
                for r in rows
                if r[
                    "frame_gap"
                ] == g
            )
        for g in sorted(
            set(
                r["frame_gap"]
                for r in rows
            )
        )
    },

    "utility_sign_counts": {
        "positive":
            sum(
                1
                for r in valid_rows
                if r[
                    "matched_delta_f1_utility"
                ] > 0
            ),

        "zero":
            sum(
                1
                for r in valid_rows
                if r[
                    "matched_delta_f1_utility"
                ] == 0
            ),

        "negative":
            sum(
                1
                for r in valid_rows
                if r[
                    "matched_delta_f1_utility"
                ] < 0
            ),
    },

    "hashes": {
        "protocol_v2":
            sha256_file(
                protocol_v2_path
            ),

        "dataset_v2":
            sha256_file(
                dataset_v2_path
            ),
    },
}


summary_path = (
    M3B_ROOT
    / "dataset_summary_v2.json"
)

summary_path.write_text(
    json.dumps(
        summary,
        indent=2,
    ),
    encoding="utf-8",
)


print("=" * 80)
print("M3B-A V2 MATCHED PRE/POST DATASET")
print("=" * 80)

print(
    "total rows:",
    summary["total_rows"],
)

print(
    "valid utility rows:",
    summary[
        "valid_utility_rows"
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
    "discovery valid:",
    summary[
        "discovery_valid_utility_rows"
    ],
)

print(
    "validation valid:",
    summary[
        "validation_valid_utility_rows"
    ],
)

print(
    "contributing sequences:",
    summary[
        "contributing_sequences"
    ],
)

print(
    "discovery contributing sequences:",
    summary[
        "discovery_contributing_sequences"
    ],
)

print(
    "validation contributing sequences:",
    summary[
        "validation_contributing_sequences"
    ],
)

print(
    "frame-gap counts:",
    summary[
        "frame_gap_counts"
    ],
)

print(
    "utility sign counts:",
    summary[
        "utility_sign_counts"
    ],
)

print()
print(
    "protocol V2 SHA256:",
    summary[
        "hashes"
    ][
        "protocol_v2"
    ],
)

print(
    "dataset V2 SHA256:",
    summary[
        "hashes"
    ][
        "dataset_v2"
    ],
)

print()
print(
    "protocol:",
    protocol_v2_path,
)

print(
    "dataset:",
    dataset_v2_path,
)

print(
    "summary:",
    summary_path,
)

print()
print(
    "M3B-A V2 DATASET BUILD COMPLETE"
)
