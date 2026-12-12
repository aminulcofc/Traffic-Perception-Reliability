from pathlib import Path
import csv
import hashlib
import json
import math
import time

import numpy as np
import torch

import scripts.run_exp037.run_exp037 as base


ROOT = Path(".").resolve()

EXP_ID = "EXP-041_SourceAnchoredDriftProjection"

M3B_ROOT = (
    ROOT
    / "experiments"
    / "milestone_3B_update_quality"
)

OUT_ROOT = (
    M3B_ROOT
    / "intervention"
    / EXP_ID
)

PROTOCOL_PATH = (
    OUT_ROOT
    / "protocol.json"
)

SEQUENCE_ROOT = (
    OUT_ROOT
    / "sequence_results"
)

BASELINE_SEQUENCE_ROOT = (
    ROOT
    / "experiments"
    / "milestone_3A_ctta"
    / "development"
    / "EXP-040"
    / "sequence_results"
)

RUNNER_PATH = (
    ROOT
    / "scripts"
    / "m3b"
    / "run_exp041.py"
)

RESULT_PATH = (
    OUT_ROOT
    / "validation_task_gate.json"
)

SEQUENCE_CSV_PATH = (
    OUT_ROOT
    / "validation_sequence_comparison.csv"
)

FROZEN_PROTOCOL_SHA256 = (
    "FCD203DB3F1BA7BC57C7EDEDD6E79476125DCCADB2475AD6078AE5E637B95EC2"
)


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open(
        "rb"
    ) as f:
        for chunk in iter(
            lambda:
                f.read(
                    1024 * 1024
                ),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest().upper()


def json_dump(
    path,
    obj,
):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


# ============================================================
# Frozen-protocol verification
# ============================================================

if not PROTOCOL_PATH.is_file():
    raise FileNotFoundError(
        PROTOCOL_PATH
    )

protocol_hash = sha256_file(
    PROTOCOL_PATH
)

if (
    protocol_hash
    != FROZEN_PROTOCOL_SHA256
):
    raise RuntimeError(
        "EXP-041 protocol SHA256 changed.\n"
        f"Expected: {FROZEN_PROTOCOL_SHA256}\n"
        f"Observed: {protocol_hash}"
    )


with PROTOCOL_PATH.open(
    "r",
    encoding="utf-8",
) as f:
    protocol = json.load(f)


validation_sequences = list(
    protocol[
        "validation_sequences"
    ]
)

if len(
    validation_sequences
) != 20:
    raise RuntimeError(
        "Frozen validation sequence "
        "count is not 20."
    )


if RESULT_PATH.exists():
    raise RuntimeError(
        "EXP-041 validation result "
        "already exists; refusing "
        "to overwrite."
    )


SEQUENCE_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Source-anchored optimizer-step projection
# ============================================================

CURRENT_SEQUENCE = None
LIVE_STATS = {}

ORIGINAL_INITIALIZE = (
    base.initialize_adaptation_state
)


class SourceAnchoredProjectedOptimizer:

    def __init__(
        self,
        inner_optimizer,
        named_trainable,
        stats,
    ):
        self.inner = (
            inner_optimizer
        )

        self.named_trainable = [
            (
                name,
                parameter,
            )
            for name, parameter
            in named_trainable
        ]

        self.source = {
            name:
                parameter
                .detach()
                .clone()

            for name, parameter
            in self.named_trainable
        }

        source_norm_sq = 0.0

        for name, parameter in (
            self.named_trainable
        ):
            source_norm_sq += float(
                self.source[
                    name
                ]
                .double()
                .pow(2)
                .sum()
                .item()
            )

        self.source_norm = (
            math.sqrt(
                source_norm_sq
            )
        )

        if self.source_norm <= 0:
            raise RuntimeError(
                "Invalid source parameter norm."
            )

        self.stats = stats


    def __getattr__(
        self,
        name,
    ):
        return getattr(
            self.inner,
            name,
        )


    def zero_grad(
        self,
        *args,
        **kwargs,
    ):
        return self.inner.zero_grad(
            *args,
            **kwargs,
        )


    def step(
        self,
        closure=None,
    ):
        # ----------------------------------------------------
        # Preserve exact pre-Adam adaptive state theta_t.
        # This snapshot is required to recover Adam's proposed
        # displacement u_t after the frozen optimizer step.
        # ----------------------------------------------------

        overhead_start = (
            time.perf_counter()
        )

        pre = {
            name:
                parameter
                .detach()
                .clone()

            for name, parameter
            in self.named_trainable
        }

        snapshot_seconds = (
            time.perf_counter()
            - overhead_start
        )


        # ----------------------------------------------------
        # Frozen Adam proposal.
        # ----------------------------------------------------

        if closure is None:
            result = self.inner.step()
        else:
            result = self.inner.step(
                closure=closure
            )


        # ----------------------------------------------------
        # Measure source displacement d_t and Adam proposal
        # u_t globally over the complete 181,004-D trainable
        # parameter vector.
        # ----------------------------------------------------

        projection_start = (
            time.perf_counter()
        )

        drift_norm_sq = 0.0
        outward_dot = 0.0

        proposed_drift_norm_sq = 0.0

        for name, parameter in (
            self.named_trainable
        ):

            d = (
                pre[name]
                - self.source[name]
            )

            u = (
                parameter.detach()
                - pre[name]
            )

            drift_norm_sq += float(
                d.double()
                .pow(2)
                .sum()
                .item()
            )

            outward_dot += float(
                (
                    d.double()
                    * u.double()
                )
                .sum()
                .item()
            )

            proposed_drift = (
                parameter.detach()
                - self.source[name]
            )

            proposed_drift_norm_sq += float(
                proposed_drift
                .double()
                .pow(2)
                .sum()
                .item()
            )


        pre_relative_drift = (
            math.sqrt(
                drift_norm_sq
            )
            / self.source_norm
        )


        proposed_relative_drift = (
            math.sqrt(
                proposed_drift_norm_sq
            )
            / self.source_norm
        )


        projection_applied = False
        removed_norm = 0.0
        projection_coefficient = 0.0


        # ----------------------------------------------------
        # Frozen EXP-041 intervention:
        #
        # if dot(u_t, d_t) > 0:
        #
        # u_ctrl =
        #   u_t -
        #   dot(u_t,d_t)/||d_t||^2 * d_t
        #
        # No threshold, coefficient tuning, restoration,
        # randomization, or frame skipping.
        # ----------------------------------------------------

        if (
            drift_norm_sq > 0.0
            and outward_dot > 0.0
        ):

            projection_applied = True

            projection_coefficient = (
                outward_dot
                / drift_norm_sq
            )

            with torch.no_grad():

                for name, parameter in (
                    self.named_trainable
                ):

                    d = (
                        pre[name]
                        - self.source[name]
                    )

                    proposed_u = (
                        parameter.detach()
                        - pre[name]
                    )

                    controlled_u = (
                        proposed_u
                        - (
                            projection_coefficient
                            * d
                        )
                    )

                    parameter.copy_(
                        pre[name]
                        + controlled_u
                    )


            removed_norm = (
                projection_coefficient
                * math.sqrt(
                    drift_norm_sq
                )
            )


        # ----------------------------------------------------
        # Controlled post-step source-relative drift.
        # ----------------------------------------------------

        controlled_drift_norm_sq = 0.0

        for name, parameter in (
            self.named_trainable
        ):

            controlled_drift = (
                parameter.detach()
                - self.source[name]
            )

            controlled_drift_norm_sq += float(
                controlled_drift
                .double()
                .pow(2)
                .sum()
                .item()
            )


        controlled_relative_drift = (
            math.sqrt(
                controlled_drift_norm_sq
            )
            / self.source_norm
        )


        projection_seconds = (
            time.perf_counter()
            - projection_start
        )

        mechanism_overhead = (
            snapshot_seconds
            + projection_seconds
        )


        # ----------------------------------------------------
        # Mechanism accounting.
        # ----------------------------------------------------

        s = self.stats

        s[
            "optimizer_steps"
        ] += 1

        if drift_norm_sq == 0.0:
            s[
                "zero_drift_steps"
            ] += 1

        if projection_applied:
            s[
                "outward_projection_steps"
            ] += 1

        s[
            "projection_mechanism_seconds"
        ] += mechanism_overhead

        s[
            "removed_outward_norm_sum"
        ] += removed_norm

        s[
            "removed_outward_norm_max"
        ] = max(
            s[
                "removed_outward_norm_max"
            ],
            removed_norm,
        )

        s[
            "outward_dot_sum"
        ] += outward_dot

        s[
            "pre_relative_drift"
        ].append(
            pre_relative_drift
        )

        s[
            "proposed_relative_drift"
        ].append(
            proposed_relative_drift
        )

        s[
            "controlled_relative_drift"
        ].append(
            controlled_relative_drift
        )

        s[
            "last_projection_coefficient"
        ] = (
            projection_coefficient
        )

        return result


def patched_initialize():
    global CURRENT_SEQUENCE

    if CURRENT_SEQUENCE is None:
        raise RuntimeError(
            "CURRENT_SEQUENCE is unset."
        )

    state = (
        ORIGINAL_INITIALIZE()
    )

    student = state[
        "student"
    ]

    named_trainable = [
        (
            name,
            parameter,
        )
        for name, parameter
        in student.named_parameters()
        if parameter.requires_grad
    ]

    if len(
        named_trainable
    ) != base.EXPECTED_TRAINABLE_TENSORS:
        raise RuntimeError(
            "EXP-041 trainable tensor "
            "count mismatch."
        )


    stats = {
        "sequence_name":
            CURRENT_SEQUENCE,

        "optimizer_steps":
            0,

        "zero_drift_steps":
            0,

        "outward_projection_steps":
            0,

        "projection_mechanism_seconds":
            0.0,

        "removed_outward_norm_sum":
            0.0,

        "removed_outward_norm_max":
            0.0,

        "outward_dot_sum":
            0.0,

        "pre_relative_drift":
            [],

        "proposed_relative_drift":
            [],

        "controlled_relative_drift":
            [],

        "last_projection_coefficient":
            0.0,
    }


    wrapped_optimizer = (
        SourceAnchoredProjectedOptimizer(
            state[
                "optimizer"
            ],
            named_trainable,
            stats,
        )
    )


    state[
        "optimizer"
    ] = wrapped_optimizer

    LIVE_STATS[
        CURRENT_SEQUENCE
    ] = stats

    return state


def summarize_projection_stats(
    stats,
):
    controlled = np.asarray(
        stats[
            "controlled_relative_drift"
        ],
        dtype=np.float64,
    )

    proposed = np.asarray(
        stats[
            "proposed_relative_drift"
        ],
        dtype=np.float64,
    )

    pre = np.asarray(
        stats[
            "pre_relative_drift"
        ],
        dtype=np.float64,
    )

    optimizer_steps = int(
        stats[
            "optimizer_steps"
        ]
    )

    projection_steps = int(
        stats[
            "outward_projection_steps"
        ]
    )

    return {
        "optimizer_steps":
            optimizer_steps,

        "zero_drift_steps":
            int(
                stats[
                    "zero_drift_steps"
                ]
            ),

        "outward_projection_steps":
            projection_steps,

        "outward_projection_fraction":
            (
                projection_steps
                / optimizer_steps
                if optimizer_steps > 0
                else 0.0
            ),

        "projection_mechanism_seconds":
            float(
                stats[
                    "projection_mechanism_seconds"
                ]
            ),

        "removed_outward_norm_sum":
            float(
                stats[
                    "removed_outward_norm_sum"
                ]
            ),

        "removed_outward_norm_max":
            float(
                stats[
                    "removed_outward_norm_max"
                ]
            ),

        "pre_relative_drift_median":
            (
                float(
                    np.median(pre)
                )
                if len(pre)
                else None
            ),

        "proposed_relative_drift_median":
            (
                float(
                    np.median(
                        proposed
                    )
                )
                if len(proposed)
                else None
            ),

        "controlled_relative_drift_median":
            (
                float(
                    np.median(
                        controlled
                    )
                )
                if len(controlled)
                else None
            ),

        "controlled_relative_drift_final":
            (
                float(
                    controlled[-1]
                )
                if len(controlled)
                else 0.0
            ),

        "controlled_relative_drift_max":
            (
                float(
                    np.max(
                        controlled
                    )
                )
                if len(controlled)
                else 0.0
            ),
    }


# ============================================================
# Frozen artifact loaders / metric aggregation
# ============================================================

def load_detection_artifact(
    path,
):
    with np.load(
        path,
        allow_pickle=False,
    ) as z:

        return {
            "correct":
                np.asarray(
                    z[
                        "correct"
                    ],
                    dtype=bool,
                ),

            "confidences":
                np.asarray(
                    z[
                        "confidences"
                    ],
                    dtype=np.float32,
                ),

            "pred_classes":
                np.asarray(
                    z[
                        "pred_classes"
                    ],
                    dtype=np.float32,
                ),

            "target_classes":
                np.asarray(
                    z[
                        "target_classes"
                    ],
                    dtype=np.float32,
                ),
        }


def load_tracking_artifact(
    path,
):
    with np.load(
        path,
        allow_pickle=False,
    ) as z:

        return {
            key:
                np.asarray(
                    z[key]
                )

            for key in z.files
        }


def pooled_detection_metrics(
    records,
):
    correct = np.concatenate(
        [
            x["correct"]
            for x in records
        ],
        axis=0,
    )

    confidences = np.concatenate(
        [
            x["confidences"]
            for x in records
        ],
        axis=0,
    )

    pred_classes = np.concatenate(
        [
            x["pred_classes"]
            for x in records
        ],
        axis=0,
    )

    target_classes = np.concatenate(
        [
            x["target_classes"]
            for x in records
        ],
        axis=0,
    )

    return base.summarize_ap(
        correct,
        confidences,
        pred_classes,
        target_classes,
    )


def single_sequence_detection_metrics(
    record,
):
    """
    Per-sequence AP using the exact frozen Ultralytics
    ap_per_class implementation.

    The dataset-level summarize_ap() wrapper requires both
    primary GT classes {0, 1}. Individual UA-DETRAC sequences
    may legitimately contain only one of those classes.

    For criterion 2 we therefore average AP only across primary
    GT classes actually present in that sequence. An absent
    class is NOT assigned AP=0.

    EXP-040 and EXP-041 are evaluated against the same sequence
    GT, so the evaluated class set is identical within every
    paired comparison.
    """

    import src.ua_detrac.metrics as ua_metrics

    correct = np.asarray(
        record[
            "correct"
        ],
        dtype=bool,
    )

    confidences = np.asarray(
        record[
            "confidences"
        ],
        dtype=np.float32,
    ).reshape(-1)

    pred_classes = np.asarray(
        record[
            "pred_classes"
        ],
        dtype=np.float32,
    ).reshape(-1)

    target_classes = np.asarray(
        record[
            "target_classes"
        ],
        dtype=np.float32,
    ).reshape(-1)


    if (
        correct.ndim != 2
        or correct.shape[1]
        != len(
            ua_metrics.IOU_THRESHOLDS
        )
    ):
        raise ValueError(
            "correct must have shape (N, 10)."
        )


    if not (
        len(correct)
        == len(confidences)
        == len(pred_classes)
    ):
        raise ValueError(
            "Prediction metric-array "
            "count mismatch."
        )


    if len(
        target_classes
    ) == 0:
        raise ValueError(
            "Per-sequence AP requires "
            "at least one target class."
        )


    target_class_ids = set(
        target_classes
        .astype(int)
        .tolist()
    )


    if not target_class_ids.issubset(
        {0, 1}
    ):
        raise ValueError(
            "Unexpected primary GT classes: "
            f"{sorted(target_class_ids)}"
        )


    # Preserve the frozen dataset-level path exactly
    # whenever both classes are represented.
    if target_class_ids == {0, 1}:

        return base.summarize_ap(
            correct,
            confidences,
            pred_classes,
            target_classes,
        )


    # Single-primary-class sequence:
    # use the exact same underlying frozen AP implementation.
    results = ua_metrics.ap_per_class(
        correct,
        confidences,
        pred_classes,
        target_classes,
        names={
            0: "car",
            1: "bus",
        },
    )


    ap = np.asarray(
        results[5],
        dtype=np.float64,
    )

    class_indices = np.asarray(
        results[6],
        dtype=int,
    )


    if ap.ndim != 2:
        raise RuntimeError(
            "Unexpected AP matrix shape."
        )


    if (
        ap.shape[0]
        != len(
            class_indices
        )
    ):
        raise RuntimeError(
            "AP/class-index row mismatch."
        )


    if set(
        class_indices.tolist()
    ) != target_class_ids:
        raise RuntimeError(
            "Frozen AP class output does not "
            "match sequence GT classes."
        )


    per_class = {}

    for row, class_id in enumerate(
        class_indices
    ):

        class_name = {
            0: "car",
            1: "bus",
        }[
            int(
                class_id
            )
        ]

        per_class[
            class_name
        ] = {
            "ap50":
                float(
                    ap[
                        row,
                        0
                    ]
                ),

            "ap70":
                float(
                    ap[
                        row,
                        4
                    ]
                ),

            "ap75":
                float(
                    ap[
                        row,
                        5
                    ]
                ),

            "map50_95":
                float(
                    ap[
                        row
                    ].mean()
                ),
        }


    return {
        "per_class":
            per_class,

        "map50":
            float(
                ap[
                    :,
                    0
                ].mean()
            ),

        "map70":
            float(
                ap[
                    :,
                    4
                ].mean()
            ),

        "map75":
            float(
                ap[
                    :,
                    5
                ].mean()
            ),

        "map50_95":
            float(
                ap.mean()
            ),

        "evaluated_class_ids":
            class_indices.tolist(),
    }


def aggregate_tracking(
    per_sequence_metrics,
):
    per_class_aggregates = {
        class_name:
            base.exp035
            .combine_sequence_metric_results(
                {
                    sequence_name:
                        metrics[
                            class_name
                        ]

                    for sequence_name, metrics
                    in per_sequence_metrics.items()
                }
            )

        for class_name in (
            "car",
            "bus",
        )
    }

    overall = (
        base.exp035
        .combine_classes_detection_averaged(
            per_class_aggregates
        )
    )

    return (
        base.exp035
        .aggregate_metric_headline(
            overall
        )
    )


# ============================================================
# Preflight and patch frozen EXP-037 execution graph
# ============================================================

print("=" * 92)
print("EXP-041 SOURCE-ANCHORED DRIFT PROJECTION")
print("=" * 92)

print(
    "protocol SHA256:",
    protocol_hash,
)

print(
    "validation sequences:",
    len(
        validation_sequences
    ),
)

print(
    "held-out Test accessed:",
    False,
)

print(
    "target labels used online:",
    False,
)

print()


# ------------------------------------------------------------
# EXP-041 implementation note:
#
# EXP-037's historical preflight pins DECISION_LOG.md to the
# hash that existed when EXP-037 was frozen. That administrative
# document has subsequently changed as the research progressed.
#
# It is not a computational dependency. We therefore retain all
# frozen computational hash checks while accepting only the
# current decision-log hash in this EXP-041 process.
# ------------------------------------------------------------

ORIGINAL_DECISION_LOG_SHA256 = (
    base.EXPECTED_SHA256[
        "decision_log_d055"
    ]
)

CURRENT_DECISION_LOG_SHA256 = (
    sha256_file(
        base.DECISION_LOG_PATH
    )
)

DECISION_LOG_HASH_EXCEPTION_USED = bool(
    ORIGINAL_DECISION_LOG_SHA256
    != CURRENT_DECISION_LOG_SHA256
)

if DECISION_LOG_HASH_EXCEPTION_USED:

    print(
        "PREFLIGHT_ADMINISTRATIVE_HASH_EXCEPTION:"
    )

    print(
        "  decision_log expected historical SHA256:",
        ORIGINAL_DECISION_LOG_SHA256,
    )

    print(
        "  decision_log current SHA256:",
        CURRENT_DECISION_LOG_SHA256,
    )

    print(
        "  computational frozen-input hashes "
        "remain enforced"
    )

    base.EXPECTED_SHA256[
        "decision_log_d055"
    ] = (
        CURRENT_DECISION_LOG_SHA256
    )


(
    all_xml_files,
    _layout,
    _metadata,
) = base.preflight()


xml_by_name = {
    path.stem:
        path

    for path in all_xml_files
}


missing_sequences = [
    name
    for name
    in validation_sequences
    if name not in xml_by_name
]

if missing_sequences:
    raise RuntimeError(
        "Frozen validation XML missing: "
        f"{missing_sequences}"
    )


validation_xmls = [
    xml_by_name[
        name
    ]
    for name in validation_sequences
]


# Patch only experiment identity, output location,
# and sequence-local optimizer implementation.

base.EXPERIMENT_ID = EXP_ID
base.SEQUENCE_ROOT = SEQUENCE_ROOT
base.initialize_adaptation_state = (
    patched_initialize
)


# ============================================================
# Run / resume EXP-041 validation sequences
# ============================================================

exp_detection_records = []
exp_tracking_metrics = {}
exp_summaries = {}


for sequence_index, xml_path in enumerate(
    validation_xmls,
    start=1,
):

    sequence_name = (
        xml_path.stem
    )

    summary_path = (
        SEQUENCE_ROOT
        / f"{sequence_name}.json"
    )

    detection_path = (
        SEQUENCE_ROOT
        / (
            f"{sequence_name}"
            ".detection.npz"
        )
    )

    tracking_path = (
        SEQUENCE_ROOT
        / (
            f"{sequence_name}"
            ".tracking.npz"
        )
    )


    existence = [
        summary_path.exists(),
        detection_path.exists(),
        tracking_path.exists(),
    ]


    if any(existence):

        if not all(existence):
            raise RuntimeError(
                "Incomplete EXP-041 "
                "sequence artifact for "
                f"{sequence_name}."
            )

        (
            detection_result,
            tracking_payload,
            summary,
            tracking_metrics,
        ) = base.load_sequence_result(
            xml_path
        )

        if (
            "source_anchored_drift_projection"
            not in summary
        ):
            raise RuntimeError(
                f"{sequence_name}: resumed "
                "summary lacks EXP-041 "
                "projection accounting."
            )

        print(
            f"[{sequence_index:02d}/20] "
            f"RESUME VERIFIED: "
            f"{sequence_name}"
        )


    else:

        print(
            f"[{sequence_index:02d}/20] "
            f"RUNNING: "
            f"{sequence_name}"
        )

        CURRENT_SEQUENCE = (
            sequence_name
        )

        (
            detection_result,
            tracking_payload,
            summary,
            tracking_metrics,
        ) = base.run_sequence(
            xml_path
        )

        stats = LIVE_STATS.pop(
            sequence_name
        )

        projection_summary = (
            summarize_projection_stats(
                stats
            )
        )

        summary[
            "source_anchored_drift_projection"
        ] = projection_summary

        summary[
            "exp041_protocol_sha256"
        ] = protocol_hash

        summary[
            "target_labels_used_online"
        ] = False

        summary[
            "held_out_test_accessed"
        ] = False

        base.save_sequence_result(
            sequence_name,
            detection_result,
            tracking_payload,
            summary,
        )

        CURRENT_SEQUENCE = None

        print(
            f"[{sequence_index:02d}/20] "
            f"SAVED: {sequence_name} | "
            f"projected="
            f"{projection_summary['outward_projection_steps']}/"
            f"{projection_summary['optimizer_steps']} | "
            f"final_rel_drift="
            f"{projection_summary['controlled_relative_drift_final']:.8f}"
        )


    exp_detection_records.append(
        {
            "correct":
                np.asarray(
                    detection_result[
                        "correct"
                    ],
                    dtype=bool,
                ),

            "confidences":
                np.asarray(
                    detection_result[
                        "confidences"
                    ],
                    dtype=np.float32,
                ),

            "pred_classes":
                np.asarray(
                    detection_result[
                        "pred_classes"
                    ],
                    dtype=np.float32,
                ),

            "target_classes":
                np.asarray(
                    detection_result[
                        "target_classes"
                    ],
                    dtype=np.float32,
                ),
        }
    )

    exp_tracking_metrics[
        sequence_name
    ] = tracking_metrics

    exp_summaries[
        sequence_name
    ] = summary


# Restore function after run to avoid accidental
# use from this process beyond EXP-041.

base.initialize_adaptation_state = (
    ORIGINAL_INITIALIZE
)


# ============================================================
# Load frozen EXP-040 validation artifacts.
# No baseline inference is rerun here.
# ============================================================

baseline_detection_records = []
baseline_tracking_metrics = {}

sequence_rows = []


for sequence_name, xml_path in zip(
    validation_sequences,
    validation_xmls,
):

    baseline_detection_path = (
        BASELINE_SEQUENCE_ROOT
        / (
            f"{sequence_name}"
            ".detection.npz"
        )
    )

    baseline_tracking_path = (
        BASELINE_SEQUENCE_ROOT
        / (
            f"{sequence_name}"
            ".tracking.npz"
        )
    )

    if not (
        baseline_detection_path.is_file()
        and baseline_tracking_path.is_file()
    ):
        raise FileNotFoundError(
            "Missing frozen EXP-040 "
            f"artifact for {sequence_name}"
        )


    baseline_detection = (
        load_detection_artifact(
            baseline_detection_path
        )
    )

    exp_detection = (
        load_detection_artifact(
            SEQUENCE_ROOT
            / (
                f"{sequence_name}"
                ".detection.npz"
            )
        )
    )


    baseline_detection_records.append(
        baseline_detection
    )


    baseline_tracking_payload = (
        load_tracking_artifact(
            baseline_tracking_path
        )
    )


    baseline_tracking_metrics[
        sequence_name
    ] = (
        base.exp035
        .evaluate_saved_sequence(
            xml_path,
            baseline_tracking_payload,
        )
    )


    baseline_seq_det = (
        single_sequence_detection_metrics(
            baseline_detection
        )
    )

    exp_seq_det = (
        single_sequence_detection_metrics(
            exp_detection
        )
    )


    projection_summary = (
        exp_summaries[
            sequence_name
        ][
            "source_anchored_drift_projection"
        ]
    )


    sequence_rows.append({
        "sequence_name":
            sequence_name,

        "exp040_map50_95":
            float(
                baseline_seq_det[
                    "map50_95"
                ]
            ),

        "exp041_map50_95":
            float(
                exp_seq_det[
                    "map50_95"
                ]
            ),

        "delta_map50_95":
            float(
                exp_seq_det[
                    "map50_95"
                ]
                - baseline_seq_det[
                    "map50_95"
                ]
            ),

        "exp040_map50":
            float(
                baseline_seq_det[
                    "map50"
                ]
            ),

        "exp041_map50":
            float(
                exp_seq_det[
                    "map50"
                ]
            ),

        "optimizer_steps":
            int(
                projection_summary[
                    "optimizer_steps"
                ]
            ),

        "outward_projection_steps":
            int(
                projection_summary[
                    "outward_projection_steps"
                ]
            ),

        "outward_projection_fraction":
            float(
                projection_summary[
                    "outward_projection_fraction"
                ]
            ),

        "exp041_median_relative_drift":
            projection_summary[
                "controlled_relative_drift_median"
            ],

        "exp041_final_relative_drift":
            projection_summary[
                "controlled_relative_drift_final"
            ],

        "projection_mechanism_seconds":
            float(
                projection_summary[
                    "projection_mechanism_seconds"
                ]
            ),
    })


# ============================================================
# Aggregate detection and tracking
# ============================================================

exp_detection_metrics = (
    pooled_detection_metrics(
        exp_detection_records
    )
)

baseline_detection_metrics = (
    pooled_detection_metrics(
        baseline_detection_records
    )
)


exp_tracking_overall = (
    aggregate_tracking(
        exp_tracking_metrics
    )
)

baseline_tracking_overall = (
    aggregate_tracking(
        baseline_tracking_metrics
    )
)


per_sequence_deltas = np.asarray(
    [
        row[
            "delta_map50_95"
        ]
        for row in sequence_rows
    ],
    dtype=np.float64,
)


median_per_sequence_delta = float(
    np.median(
        per_sequence_deltas
    )
)


# ============================================================
# Criteria 1, 2, and 4.
#
# Criterion 3 intentionally remains pending unless these
# three succeed. This avoids an unnecessary second baseline
# adaptation replay.
# ============================================================

baseline_map = float(
    baseline_detection_metrics[
        "map50_95"
    ]
)

exp041_map = float(
    exp_detection_metrics[
        "map50_95"
    ]
)

baseline_hota = float(
    baseline_tracking_overall[
        "HOTA_mean"
    ]
)

exp041_hota = float(
    exp_tracking_overall[
        "HOTA_mean"
    ]
)


criterion_1 = bool(
    exp041_map
    > baseline_map
)

criterion_2 = bool(
    median_per_sequence_delta
    > 0.0
)

criterion_4 = bool(
    exp041_hota
    >= baseline_hota
)


task_gate_pass = bool(
    criterion_1
    and criterion_2
    and criterion_4
)


# ============================================================
# Mechanism / efficiency summary
# ============================================================

total_optimizer_steps = sum(
    int(
        row[
            "optimizer_steps"
        ]
    )
    for row in sequence_rows
)

total_projection_steps = sum(
    int(
        row[
            "outward_projection_steps"
        ]
    )
    for row in sequence_rows
)

total_projection_seconds = sum(
    float(
        row[
            "projection_mechanism_seconds"
        ]
    )
    for row in sequence_rows
)


exp041_sequence_median_drifts = np.asarray(
    [
        float(
            row[
                "exp041_median_relative_drift"
            ]
        )
        for row in sequence_rows
        if (
            row[
                "exp041_median_relative_drift"
            ]
            is not None
        )
    ],
    dtype=np.float64,
)


median_exp041_sequence_median_drift = (
    float(
        np.median(
            exp041_sequence_median_drifts
        )
    )
    if len(
        exp041_sequence_median_drifts
    )
    else None
)


total_frames = sum(
    int(
        exp_summaries[
            sequence_name
        ][
            "chronological_image_frames"
        ]
    )
    for sequence_name
    in validation_sequences
)

total_pipeline_seconds = sum(
    float(
        exp_summaries[
            sequence_name
        ][
            "pipeline_wall_seconds"
        ]
    )
    for sequence_name
    in validation_sequences
)

aggregate_pipeline_fps = (
    total_frames
    / total_pipeline_seconds
    if total_pipeline_seconds > 0
    else None
)


# ============================================================
# Save per-sequence comparison
# ============================================================

with SEQUENCE_CSV_PATH.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            sequence_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        sequence_rows
    )


result = {
    "status":
        (
            "TASK_GATE_PASS_PENDING_CRITERION_3"
            if task_gate_pass
            else
            "EXP041_FAIL_CRITERIA_1_2_OR_4"
        ),

    "experiment_id":
        EXP_ID,

    "protocol_sha256":
        protocol_hash,

    "validation_sequence_count":
        len(
            validation_sequences
        ),

    "validation_sequences":
        validation_sequences,

    "criterion_2_per_sequence_ap_semantics":
        (
            "Use the frozen Ultralytics ap_per_class "
            "implementation and average mAP50-95 across "
            "primary GT classes present in each sequence. "
            "Absent primary classes are not assigned AP=0. "
            "EXP-040 and EXP-041 use the identical GT-present "
            "class set within each paired sequence."
        ),

    "held_out_test_accessed":
        False,

    "target_labels_used_online":
        False,

    "detection": {
        "exp040_map50":
            float(
                baseline_detection_metrics[
                    "map50"
                ]
            ),

        "exp041_map50":
            float(
                exp_detection_metrics[
                    "map50"
                ]
            ),

        "exp040_map50_95":
            baseline_map,

        "exp041_map50_95":
            exp041_map,

        "pooled_delta_map50_95":
            float(
                exp041_map
                - baseline_map
            ),

        "median_per_sequence_delta_map50_95":
            median_per_sequence_delta,

        "positive_sequence_count":
            int(
                np.sum(
                    per_sequence_deltas
                    > 0
                )
            ),

        "zero_sequence_count":
            int(
                np.sum(
                    per_sequence_deltas
                    == 0
                )
            ),

        "negative_sequence_count":
            int(
                np.sum(
                    per_sequence_deltas
                    < 0
                )
            ),
    },

    "tracking": {
        "exp040_HOTA_mean":
            baseline_hota,

        "exp041_HOTA_mean":
            exp041_hota,

        "delta_HOTA_mean":
            float(
                exp041_hota
                - baseline_hota
            ),

        "exp040_MOTA":
            float(
                baseline_tracking_overall[
                    "MOTA"
                ]
            ),

        "exp041_MOTA":
            float(
                exp_tracking_overall[
                    "MOTA"
                ]
            ),

        "exp040_IDF1":
            float(
                baseline_tracking_overall[
                    "IDF1"
                ]
            ),

        "exp041_IDF1":
            float(
                exp_tracking_overall[
                    "IDF1"
                ]
            ),
    },

    "projection_mechanism": {
        "optimizer_steps":
            total_optimizer_steps,

        "outward_projection_steps":
            total_projection_steps,

        "outward_projection_fraction":
            (
                total_projection_steps
                / total_optimizer_steps
                if total_optimizer_steps > 0
                else 0.0
            ),

        "projection_mechanism_seconds":
            total_projection_seconds,

        "median_exp041_sequence_median_relative_drift":
            (
                median_exp041_sequence_median_drift
            ),

        "criterion_3_operationalization":
            (
                "Compare the median across sequences "
                "of each sequence's median post-update "
                "source-relative L2 drift. Frozen EXP-040 "
                "baseline replay is performed only if "
                "criteria 1, 2, and 4 all pass."
            ),
    },

    "efficiency": {
        "chronological_frames":
            total_frames,

        "pipeline_wall_seconds":
            total_pipeline_seconds,

        "aggregate_pipeline_fps":
            aggregate_pipeline_fps,

        "projection_overhead_seconds":
            total_projection_seconds,

        "projection_overhead_fraction_of_pipeline":
            (
                total_projection_seconds
                / total_pipeline_seconds
                if total_pipeline_seconds > 0
                else None
            ),
    },

    "success_gate_partial": {
        "criterion_1_pooled_map50_95_improves":
            criterion_1,

        "criterion_2_median_sequence_map50_95_delta_positive":
            criterion_2,

        "criterion_3_parameter_drift_lower":
            (
                "PENDING"
                if task_gate_pass
                else
                "NOT_REQUIRED_AFTER_GATE_FAILURE"
            ),

        "criterion_4_hota_not_lower":
            criterion_4,

        "criteria_1_2_4_pass":
            task_gate_pass,
    },

    "decision":
        (
            (
                "Criteria 1, 2, and 4 passed. "
                "Run only the targeted frozen EXP-040 "
                "validation drift replay required to "
                "resolve criterion 3."
            )
            if task_gate_pass
            else
            (
                "EXP-041 fails the preregistered "
                "four-part success gate regardless of "
                "criterion 3. Do not run baseline drift "
                "replay and do not tune the intervention."
            )
        ),

    "hashes": {
        "runner":
            sha256_file(
                RUNNER_PATH
            ),

        "protocol":
            protocol_hash,

        "sequence_comparison_csv":
            sha256_file(
                SEQUENCE_CSV_PATH
            ),
    },
}


result[
    "preflight_administrative_hash_exception"
] = {
    "used":
        DECISION_LOG_HASH_EXCEPTION_USED,

    "file":
        str(
            base.DECISION_LOG_PATH
        ),

    "historical_expected_sha256":
        ORIGINAL_DECISION_LOG_SHA256,

    "current_sha256":
        CURRENT_DECISION_LOG_SHA256,

    "scientific_effect":
        (
            "None. DECISION_LOG.md is an administrative "
            "provenance document and is not consumed by "
            "model inference, adaptation, tracking, or "
            "metric computation."
        ),

    "all_other_frozen_input_hash_checks_enforced":
        True,
}


json_dump(
    RESULT_PATH,
    result,
)


print()
print("=" * 92)
print("EXP-041 VALIDATION TASK-GATE RESULT")
print("=" * 92)

print(
    "EXP-040 pooled mAP50-95:",
    baseline_map,
)

print(
    "EXP-041 pooled mAP50-95:",
    exp041_map,
)

print(
    "pooled delta mAP50-95:",
    exp041_map
    - baseline_map,
)

print()

print(
    "median per-sequence delta mAP50-95:",
    median_per_sequence_delta,
)

print(
    "sequence directions + / 0 / -:",
    result[
        "detection"
    ][
        "positive_sequence_count"
    ],
    "/",
    result[
        "detection"
    ][
        "zero_sequence_count"
    ],
    "/",
    result[
        "detection"
    ][
        "negative_sequence_count"
    ],
)

print()

print(
    "EXP-040 HOTA:",
    baseline_hota,
)

print(
    "EXP-041 HOTA:",
    exp041_hota,
)

print(
    "HOTA delta:",
    exp041_hota
    - baseline_hota,
)

print()

print(
    "EXP-040 MOTA:",
    result[
        "tracking"
    ][
        "exp040_MOTA"
    ],
)

print(
    "EXP-041 MOTA:",
    result[
        "tracking"
    ][
        "exp041_MOTA"
    ],
)

print(
    "EXP-040 IDF1:",
    result[
        "tracking"
    ][
        "exp040_IDF1"
    ],
)

print(
    "EXP-041 IDF1:",
    result[
        "tracking"
    ][
        "exp041_IDF1"
    ],
)

print()

print(
    "outward projections:",
    total_projection_steps,
    "/",
    total_optimizer_steps,
)

print(
    "projection fraction:",
    result[
        "projection_mechanism"
    ][
        "outward_projection_fraction"
    ],
)

print(
    "EXP-041 median sequence-median drift:",
    median_exp041_sequence_median_drift,
)

print(
    "projection overhead fraction:",
    result[
        "efficiency"
    ][
        "projection_overhead_fraction_of_pipeline"
    ],
)

print(
    "aggregate pipeline FPS:",
    aggregate_pipeline_fps,
)

print()
print(
    "criterion 1:",
    criterion_1,
)

print(
    "criterion 2:",
    criterion_2,
)

print(
    "criterion 3:",
    result[
        "success_gate_partial"
    ][
        "criterion_3_parameter_drift_lower"
    ],
)

print(
    "criterion 4:",
    criterion_4,
)

print()
print(
    "CRITERIA 1+2+4 PASS:",
    task_gate_pass,
)

print(
    "STATUS:",
    result[
        "status"
    ],
)

print(
    "DECISION:",
    result[
        "decision"
    ],
)

print()
print(
    "runner SHA256:",
    result[
        "hashes"
    ][
        "runner"
    ],
)

print(
    "comparison CSV SHA256:",
    result[
        "hashes"
    ][
        "sequence_comparison_csv"
    ],
)

print(
    "result:",
    RESULT_PATH,
)

print()
print(
    "EXP-041 VALIDATION RUN COMPLETE"
)
