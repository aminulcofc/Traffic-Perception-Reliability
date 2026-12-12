from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import math
import warnings

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(".").resolve()

M3B = (
    ROOT
    / "experiments"
    / "milestone_3B_update_quality"
    / "analysis"
    / "M3B-A"
)

DATASET = (
    M3B
    / "frame_aligned_outcomes_v2.csv"
)

DISCOVERY_PROTOCOL = (
    M3B
    / "m3b_a_discovery_analysis_protocol.json"
)

DISCOVERY_SUMMARY = (
    M3B
    / "discovery_predictive_summary.json"
)

OUT_PROTOCOL = (
    M3B
    / "m3b_a_validation_protocol_temporal_dominance.json"
)

OUT_EFFECTS = (
    M3B
    / "validation_temporal_dominance_sequence_effects.csv"
)

OUT_RESULT = (
    M3B
    / "validation_temporal_dominance_result.json"
)

BOOTSTRAP_SEED = 20261007
BOOTSTRAP_REPS = 10000
MIN_GROUP_N = 10

RATIO_FIELD = (
    "temporal_m2_norm_ratio"
)

UTILITY_FIELD = (
    "matched_delta_f1_utility"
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

    return (
        h.hexdigest()
        .upper()
    )


def as_float(value):
    if value is None:
        return None

    value = str(
        value
    ).strip()

    if value == "":
        return None

    try:
        x = float(value)
    except ValueError:
        return None

    if not math.isfinite(x):
        return None

    return x


def bootstrap_median_ci(
    values,
):
    x = np.asarray(
        values,
        dtype=np.float64,
    )

    if len(x) == 0:
        return (
            None,
            None,
            None,
        )

    median = float(
        np.median(x)
    )

    rng = (
        np.random.default_rng(
            BOOTSTRAP_SEED
        )
    )

    boot = np.empty(
        BOOTSTRAP_REPS,
        dtype=np.float64,
    )

    for i in range(
        BOOTSTRAP_REPS
    ):
        sample = rng.choice(
            x,
            size=len(x),
            replace=True,
        )

        boot[i] = np.median(
            sample
        )

    return (
        median,

        float(
            np.quantile(
                boot,
                0.025,
            )
        ),

        float(
            np.quantile(
                boot,
                0.975,
            )
        ),
    )


# ------------------------------------------------------------
# Freeze exactly ONE validation hypothesis BEFORE
# reading validation outcomes.
# ------------------------------------------------------------

validation_protocol = {
    "phase":
        "M3B-A confirmatory validation",

    "status":
        "FROZEN_BEFORE_VALIDATION_OUTCOME_ACCESS",

    "candidate_source":
        (
            "Discovery-only M3B-A analysis. "
            "Temporal-gradient dominance showed "
            "a positive discovery harm-risk effect."
        ),

    "single_confirmatory_hypothesis":
        (
            "Among temporal-active accepted updates, "
            "temporal-gradient dominance "
            "(temporal/M2 gradient norm ratio > 1) "
            "increases the probability of negative "
            "matched next-frame F1 utility."
        ),

    "predictor":
        RATIO_FIELD,

    "fixed_boundary":
        (
            "ratio > 1 versus ratio <= 1"
        ),

    "boundary_justification":
        (
            "Intrinsic optimization boundary: "
            "the auxiliary temporal gradient becomes "
            "larger in norm than the primary M2 gradient. "
            "No target-label threshold fitting."
        ),

    "outcome":
        (
            "harm = "
            "matched_delta_f1_utility < 0"
        ),

    "sequence_effect":
        (
            "P(harm | ratio > 1) "
            "- P(harm | ratio <= 1)"
        ),

    "inferential_unit":
        "UA-DETRAC validation sequence",

    "minimum_group_n_per_sequence":
        MIN_GROUP_N,

    "alternative":
        (
            "greater than zero"
        ),

    "success_criteria": [
        (
            "median validation sequence "
            "harm-rate difference > 0"
        ),
        (
            "95% bootstrap CI lower bound "
            "for median sequence effect > 0"
        ),
        (
            "one-sided sequence-level "
            "Wilcoxon signed-rank p < 0.05"
        ),
    ],

    "validation_access_rule":
        (
            "Inspect only temporal_m2_norm_ratio "
            "and matched_delta_f1_utility on "
            "validation rows. No other predictor "
            "or alternative boundary is tested."
        ),

    "failure_rule":
        (
            "If confirmatory criteria fail, "
            "reject this candidate rather than "
            "retuning the norm-ratio threshold."
        ),

    "causal_boundary":
        (
            "Passing validation establishes "
            "predictive risk evidence only. "
            "Causal benefit still requires "
            "prospective intervention."
        ),

    "bootstrap_seed":
        BOOTSTRAP_SEED,

    "bootstrap_reps":
        BOOTSTRAP_REPS,

    "input_hashes": {
        "dataset_v2":
            sha256_file(
                DATASET
            ),

        "discovery_protocol":
            sha256_file(
                DISCOVERY_PROTOCOL
            ),

        "discovery_summary":
            sha256_file(
                DISCOVERY_SUMMARY
            ),
    },
}

OUT_PROTOCOL.write_text(
    json.dumps(
        validation_protocol,
        indent=2,
    ),
    encoding="utf-8",
)


# ------------------------------------------------------------
# NOW access only the two frozen fields from validation rows.
# ------------------------------------------------------------

by_sequence = defaultdict(
    list
)

with DATASET.open(
    "r",
    encoding="utf-8",
    newline="",
) as f:

    reader = csv.DictReader(f)

    for row in reader:

        if (
            row["split"]
            != "validation"
        ):
            continue

        ratio = as_float(
            row.get(
                RATIO_FIELD
            )
        )

        utility = as_float(
            row.get(
                UTILITY_FIELD
            )
        )

        if (
            ratio is None
            or utility is None
        ):
            continue

        by_sequence[
            row[
                "sequence_name"
            ]
        ].append({
            "ratio":
                ratio,

            "harm":
                int(
                    utility < 0.0
                ),
        })


sequence_effects = []
effect_rows = []

for sequence_name in sorted(
    by_sequence
):

    rows = by_sequence[
        sequence_name
    ]

    dominant = [
        r
        for r in rows
        if r["ratio"] > 1.0
    ]

    nondominant = [
        r
        for r in rows
        if r["ratio"] <= 1.0
    ]

    if (
        len(dominant)
        < MIN_GROUP_N
        or len(nondominant)
        < MIN_GROUP_N
    ):
        continue

    dominant_harm = float(
        np.mean(
            [
                r["harm"]
                for r
                in dominant
            ]
        )
    )

    nondominant_harm = float(
        np.mean(
            [
                r["harm"]
                for r
                in nondominant
            ]
        )
    )

    effect = float(
        dominant_harm
        - nondominant_harm
    )

    sequence_effects.append(
        effect
    )

    effect_rows.append({
        "sequence_name":
            sequence_name,

        "dominant_n":
            len(dominant),

        "nondominant_n":
            len(nondominant),

        "dominant_harm_rate":
            dominant_harm,

        "nondominant_harm_rate":
            nondominant_harm,

        "harm_rate_difference":
            effect,
    })


if not sequence_effects:
    raise RuntimeError(
        "No eligible validation "
        "sequence effects."
    )


(
    median_effect,
    ci_low,
    ci_high,
) = bootstrap_median_ci(
    sequence_effects
)


x = np.asarray(
    sequence_effects,
    dtype=np.float64,
)

if np.allclose(
    x,
    0.0,
):
    one_sided_p = 1.0
else:
    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore"
        )

        test = wilcoxon(
            x,
            zero_method="wilcox",
            alternative="greater",
            method="auto",
        )

    one_sided_p = float(
        test.pvalue
    )


positive_count = int(
    np.sum(
        x > 0
    )
)

negative_count = int(
    np.sum(
        x < 0
    )
)

zero_count = int(
    np.sum(
        x == 0
    )
)


criterion_1 = bool(
    median_effect > 0.0
)

criterion_2 = bool(
    ci_low > 0.0
)

criterion_3 = bool(
    one_sided_p < 0.05
)

passed = bool(
    criterion_1
    and criterion_2
    and criterion_3
)


with OUT_EFFECTS.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "sequence_name",
            "dominant_n",
            "nondominant_n",
            "dominant_harm_rate",
            "nondominant_harm_rate",
            "harm_rate_difference",
        ],
    )

    writer.writeheader()
    writer.writerows(
        effect_rows
    )


result = {
    "status":
        (
            "M3B_A_CONFIRMATORY_VALIDATION_PASS"
            if passed
            else
            "M3B_A_CONFIRMATORY_VALIDATION_FAIL"
        ),

    "candidate":
        "temporal_gradient_dominance_harm_risk",

    "definition":
        (
            "P(utility<0 | norm_ratio>1) "
            "- P(utility<0 | norm_ratio<=1)"
        ),

    "eligible_validation_sequences":
        len(
            sequence_effects
        ),

    "median_sequence_harm_rate_difference":
        median_effect,

    "bootstrap_95_ci":
        [
            ci_low,
            ci_high,
        ],

    "sequence_direction_counts": {
        "positive":
            positive_count,

        "negative":
            negative_count,

        "zero":
            zero_count,
    },

    "one_sided_wilcoxon_p":
        one_sided_p,

    "success_criteria": {
        "median_greater_than_zero":
            criterion_1,

        "ci_lower_greater_than_zero":
            criterion_2,

        "one_sided_p_less_than_0_05":
            criterion_3,
    },

    "confirmatory_pass":
        passed,

    "interpretation":
        (
            "PASS permits progression to a "
            "prospectively frozen causal intervention. "
            "FAIL rejects this candidate and forbids "
            "threshold retuning."
        ),

    "hashes": {
        "validation_protocol":
            sha256_file(
                OUT_PROTOCOL
            ),

        "validation_sequence_effects":
            sha256_file(
                OUT_EFFECTS
            ),

        "dataset_v2":
            sha256_file(
                DATASET
            ),
    },
}


OUT_RESULT.write_text(
    json.dumps(
        result,
        indent=2,
    ),
    encoding="utf-8",
)


print("=" * 82)
print("M3B-A TEMPORAL-DOMINANCE CONFIRMATORY VALIDATION")
print("=" * 82)

print(
    "eligible validation sequences:",
    result[
        "eligible_validation_sequences"
    ],
)

print(
    "median harm-rate difference:",
    result[
        "median_sequence_harm_rate_difference"
    ],
)

print(
    "95% bootstrap CI:",
    result[
        "bootstrap_95_ci"
    ],
)

print(
    "direction counts:",
    result[
        "sequence_direction_counts"
    ],
)

print(
    "one-sided Wilcoxon p:",
    result[
        "one_sided_wilcoxon_p"
    ],
)

print()
print(
    "criterion median > 0:",
    criterion_1,
)

print(
    "criterion CI lower > 0:",
    criterion_2,
)

print(
    "criterion p < 0.05:",
    criterion_3,
)

print()
print(
    "CONFIRMATORY PASS:",
    passed,
)

print()
print(
    "protocol SHA256:",
    result[
        "hashes"
    ][
        "validation_protocol"
    ],
)

print(
    "effects SHA256:",
    result[
        "hashes"
    ][
        "validation_sequence_effects"
    ],
)

print()
print(
    "result:",
    OUT_RESULT,
)

print(
    "effects:",
    OUT_EFFECTS,
)

print()
print(
    "M3B-A CONFIRMATORY VALIDATION COMPLETE"
)
