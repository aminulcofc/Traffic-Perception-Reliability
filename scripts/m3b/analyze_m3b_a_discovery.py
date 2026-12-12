from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import math
import warnings

import numpy as np
from scipy.stats import spearmanr, wilcoxon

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

PROTOCOL_V2 = (
    M3B
    / "m3b_a_protocol_v2.json"
)

OUT_PROTOCOL = (
    M3B
    / "m3b_a_discovery_analysis_protocol.json"
)

OUT_EFFECTS = (
    M3B
    / "discovery_sequence_effects.csv"
)

OUT_SUMMARY = (
    M3B
    / "discovery_predictive_summary.json"
)

BOOTSTRAP_SEED = 20261006
BOOTSTRAP_REPS = 10000
MIN_SEQUENCE_N = 20
MIN_BINARY_GROUP_N = 10

PREDICTORS = [
    "reliability",
    "strict_t1_pair_count",
    "temporal_loss",
    "gradient_cosine",
    "temporal_m2_norm_ratio",
]

OUTCOME = (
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

    value = str(value).strip()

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
        [
            float(v)
            for v in values
            if math.isfinite(
                float(v)
            )
        ],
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

    if len(x) == 1:
        return (
            median,
            median,
            median,
        )

    rng = (
        np.random.default_rng(
            BOOTSTRAP_SEED
        )
    )

    medians = np.empty(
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

        medians[i] = (
            np.median(sample)
        )

    low = float(
        np.quantile(
            medians,
            0.025,
        )
    )

    high = float(
        np.quantile(
            medians,
            0.975,
        )
    )

    return (
        median,
        low,
        high,
    )


def wilcoxon_against_zero(
    values,
):
    x = np.asarray(
        [
            float(v)
            for v in values
            if math.isfinite(
                float(v)
            )
        ],
        dtype=np.float64,
    )

    if len(x) == 0:
        return None

    if np.allclose(
        x,
        0.0,
    ):
        return 1.0

    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore"
        )

        result = wilcoxon(
            x,
            zero_method="wilcox",
            alternative="two-sided",
            method="auto",
        )

    return float(
        result.pvalue
    )


def sign_counts(values):
    positive = 0
    negative = 0
    zero = 0

    for value in values:
        if value > 0:
            positive += 1
        elif value < 0:
            negative += 1
        else:
            zero += 1

    return {
        "positive":
            positive,
        "negative":
            negative,
        "zero":
            zero,
    }


def holm_adjust(
    named_pvalues,
):
    valid = [
        (
            name,
            float(p)
        )
        for name, p
        in named_pvalues.items()
        if p is not None
        and math.isfinite(
            float(p)
        )
    ]

    valid.sort(
        key=lambda item:
            item[1]
    )

    m = len(valid)

    output = {}

    running_max = 0.0

    for index, (
        name,
        p,
    ) in enumerate(valid):

        adjusted = min(
            1.0,
            (
                m - index
            )
            * p,
        )

        running_max = max(
            running_max,
            adjusted,
        )

        output[name] = (
            running_max
        )

    for name in (
        named_pvalues
    ):
        output.setdefault(
            name,
            None,
        )

    return output


# ------------------------------------------------------------
# Freeze analysis specification BEFORE reading discovery outcomes.
# ------------------------------------------------------------

analysis_protocol = {
    "phase":
        "M3B-A discovery",

    "status":
        "FROZEN_BEFORE_DISCOVERY_ANALYSIS",

    "input_dataset_sha256":
        sha256_file(
            DATASET
        ),

    "upstream_protocol_sha256":
        sha256_file(
            PROTOCOL_V2
        ),

    "outcome":
        OUTCOME,

    "inferential_unit":
        "UA-DETRAC sequence",

    "discovery_only":
        True,

    "validation_outcomes_analyzed":
        False,

    "continuous_tests":
        {
            predictor:
                (
                    "Within-sequence Spearman correlation "
                    "with matched_delta_f1_utility; "
                    "summarize sequence-level rho."
                )
            for predictor
            in PREDICTORS
        },

    "natural_binary_contrasts": {
        "gradient_conflict":
            (
                "gradient_cosine < 0 versus "
                "gradient_cosine >= 0"
            ),

        "temporal_gradient_dominance":
            (
                "temporal_m2_norm_ratio > 1 versus "
                "temporal_m2_norm_ratio <= 1"
            ),
    },

    "binary_effect_definition":
        (
            "mean utility in condition-true group "
            "minus mean utility in condition-false group"
        ),

    "supportive_harm_effect":
        (
            "P(utility < 0 | condition true) "
            "- P(utility < 0 | condition false)"
        ),

    "sequence_minimum_n":
        MIN_SEQUENCE_N,

    "binary_group_minimum_n":
        MIN_BINARY_GROUP_N,

    "uncertainty":
        (
            "95% sequence-level bootstrap CI "
            "for median sequence effect"
        ),

    "supportive_test":
        (
            "Two-sided Wilcoxon signed-rank test "
            "on sequence effects, Holm corrected "
            "across the five continuous and two "
            "binary primary analyses."
        ),

    "bootstrap_seed":
        BOOTSTRAP_SEED,

    "bootstrap_reps":
        BOOTSTRAP_REPS,

    "safeguards": [
        "No validation-sequence outcome analysis.",
        "No target-label threshold search.",
        "No predictor threshold optimization.",
        (
            "Only cosine zero and norm-ratio one "
            "are used as binary boundaries because "
            "they have intrinsic optimization meaning."
        ),
        (
            "Frame count is not treated as "
            "independent replication."
        ),
        (
            "Retrospective association is not "
            "interpreted as causal intervention evidence."
        ),
    ],
}

OUT_PROTOCOL.write_text(
    json.dumps(
        analysis_protocol,
        indent=2,
    ),
    encoding="utf-8",
)


# ------------------------------------------------------------
# Stream dataset and retain DISCOVERY rows only.
# Validation outcomes are never parsed into analysis arrays.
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
            != "discovery"
        ):
            continue

        utility = as_float(
            row[
                OUTCOME
            ]
        )

        if utility is None:
            continue

        parsed = {
            "utility":
                utility,
        }

        for predictor in (
            PREDICTORS
        ):
            parsed[
                predictor
            ] = as_float(
                row.get(
                    predictor
                )
            )

        by_sequence[
            row[
                "sequence_name"
            ]
        ].append(
            parsed
        )


sequence_names = sorted(
    by_sequence
)

if len(sequence_names) != 38:
    raise RuntimeError(
        "Expected 38 contributing discovery "
        f"sequences, got {len(sequence_names)}"
    )


effects_rows = []
summary = {
    "status":
        "M3B_A_DISCOVERY_ANALYSIS_COMPLETE",

    "discovery_sequence_count":
        len(sequence_names),

    "continuous_predictors":
        {},

    "binary_contrasts":
        {},
}


# ------------------------------------------------------------
# Continuous predictor analysis
# ------------------------------------------------------------

raw_pvalues = {}

for predictor in PREDICTORS:

    seq_effects = []

    for sequence_name in (
        sequence_names
    ):

        rows = by_sequence[
            sequence_name
        ]

        pairs = [
            (
                r[
                    predictor
                ],
                r[
                    "utility"
                ],
            )
            for r in rows
            if (
                r[
                    predictor
                ]
                is not None
            )
        ]

        if (
            len(pairs)
            < MIN_SEQUENCE_N
        ):
            continue

        x = np.asarray(
            [
                p[0]
                for p in pairs
            ],
            dtype=np.float64,
        )

        y = np.asarray(
            [
                p[1]
                for p in pairs
            ],
            dtype=np.float64,
        )

        if (
            len(
                np.unique(x)
            )
            < 2
            or len(
                np.unique(y)
            )
            < 2
        ):
            continue

        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore"
            )

            rho_result = (
                spearmanr(
                    x,
                    y,
                )
            )

        rho = float(
            rho_result.statistic
        )

        if not math.isfinite(
            rho
        ):
            continue

        seq_effects.append(
            rho
        )

        effects_rows.append({
            "analysis":
                "continuous_spearman",

            "predictor_or_contrast":
                predictor,

            "sequence_name":
                sequence_name,

            "n":
                len(pairs),

            "effect":
                rho,

            "harm_rate_effect":
                "",
        })

    (
        median,
        ci_low,
        ci_high,
    ) = bootstrap_median_ci(
        seq_effects
    )

    pvalue = (
        wilcoxon_against_zero(
            seq_effects
        )
    )

    raw_pvalues[
        "continuous:"
        + predictor
    ] = pvalue

    summary[
        "continuous_predictors"
    ][
        predictor
    ] = {
        "eligible_sequences":
            len(seq_effects),

        "median_sequence_spearman_rho":
            median,

        "bootstrap_95_ci":
            [
                ci_low,
                ci_high,
            ],

        "sequence_direction_counts":
            sign_counts(
                seq_effects
            ),

        "wilcoxon_raw_p":
            pvalue,
    }


# ------------------------------------------------------------
# Natural binary contrasts
# ------------------------------------------------------------

CONTRASTS = {
    "gradient_conflict_minus_aligned":
        {
            "predictor":
                "gradient_cosine",

            "condition":
                lambda x:
                    x < 0.0,

            "true_label":
                "conflict",

            "false_label":
                "aligned_or_zero",
        },

    "temporal_dominant_minus_not_dominant":
        {
            "predictor":
                "temporal_m2_norm_ratio",

            "condition":
                lambda x:
                    x > 1.0,

            "true_label":
                "temporal_dominant",

            "false_label":
                "not_temporal_dominant",
        },
}


for contrast_name, spec in (
    CONTRASTS.items()
):

    utility_effects = []
    harm_effects = []

    predictor = spec[
        "predictor"
    ]

    for sequence_name in (
        sequence_names
    ):

        rows = [
            r
            for r in by_sequence[
                sequence_name
            ]
            if r[
                predictor
            ]
            is not None
        ]

        true_group = [
            r
            for r in rows
            if spec[
                "condition"
            ](
                r[
                    predictor
                ]
            )
        ]

        false_group = [
            r
            for r in rows
            if not spec[
                "condition"
            ](
                r[
                    predictor
                ]
            )
        ]

        if (
            len(true_group)
            < MIN_BINARY_GROUP_N
            or len(false_group)
            < MIN_BINARY_GROUP_N
        ):
            continue

        true_utility = (
            np.asarray(
                [
                    r[
                        "utility"
                    ]
                    for r
                    in true_group
                ],
                dtype=np.float64,
            )
        )

        false_utility = (
            np.asarray(
                [
                    r[
                        "utility"
                    ]
                    for r
                    in false_group
                ],
                dtype=np.float64,
            )
        )

        utility_effect = float(
            true_utility.mean()
            - false_utility.mean()
        )

        true_harm = float(
            np.mean(
                true_utility
                < 0.0
            )
        )

        false_harm = float(
            np.mean(
                false_utility
                < 0.0
            )
        )

        harm_effect = (
            true_harm
            - false_harm
        )

        utility_effects.append(
            utility_effect
        )

        harm_effects.append(
            harm_effect
        )

        effects_rows.append({
            "analysis":
                "natural_binary_contrast",

            "predictor_or_contrast":
                contrast_name,

            "sequence_name":
                sequence_name,

            "n":
                (
                    len(true_group)
                    + len(false_group)
                ),

            "effect":
                utility_effect,

            "harm_rate_effect":
                harm_effect,
        })

    (
        median,
        ci_low,
        ci_high,
    ) = bootstrap_median_ci(
        utility_effects
    )

    (
        harm_median,
        harm_ci_low,
        harm_ci_high,
    ) = bootstrap_median_ci(
        harm_effects
    )

    pvalue = (
        wilcoxon_against_zero(
            utility_effects
        )
    )

    raw_pvalues[
        "contrast:"
        + contrast_name
    ] = pvalue

    summary[
        "binary_contrasts"
    ][
        contrast_name
    ] = {
        "definition":
            (
                spec[
                    "true_label"
                ]
                + " minus "
                + spec[
                    "false_label"
                ]
            ),

        "eligible_sequences":
            len(
                utility_effects
            ),

        "median_sequence_mean_utility_difference":
            median,

        "utility_bootstrap_95_ci":
            [
                ci_low,
                ci_high,
            ],

        "utility_direction_counts":
            sign_counts(
                utility_effects
            ),

        "median_sequence_harm_rate_difference":
            harm_median,

        "harm_rate_bootstrap_95_ci":
            [
                harm_ci_low,
                harm_ci_high,
            ],

        "harm_direction_counts":
            sign_counts(
                harm_effects
            ),

        "wilcoxon_raw_p":
            pvalue,
    }


# ------------------------------------------------------------
# Holm correction across the 7 frozen analyses
# ------------------------------------------------------------

adjusted = holm_adjust(
    raw_pvalues
)

for predictor in (
    PREDICTORS
):
    key = (
        "continuous:"
        + predictor
    )

    summary[
        "continuous_predictors"
    ][
        predictor
    ][
        "holm_adjusted_p"
    ] = adjusted[
        key
    ]


for contrast_name in (
    CONTRASTS
):
    key = (
        "contrast:"
        + contrast_name
    )

    summary[
        "binary_contrasts"
    ][
        contrast_name
    ][
        "holm_adjusted_p"
    ] = adjusted[
        key
    ]


# ------------------------------------------------------------
# Save sequence effects and summary
# ------------------------------------------------------------

with OUT_EFFECTS.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:

    fieldnames = [
        "analysis",
        "predictor_or_contrast",
        "sequence_name",
        "n",
        "effect",
        "harm_rate_effect",
    ]

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames,
    )

    writer.writeheader()
    writer.writerows(
        effects_rows
    )


summary[
    "hashes"
] = {
    "analysis_protocol":
        sha256_file(
            OUT_PROTOCOL
        ),

    "sequence_effects":
        sha256_file(
            OUT_EFFECTS
        ),

    "input_dataset":
        sha256_file(
            DATASET
        ),
}


OUT_SUMMARY.write_text(
    json.dumps(
        summary,
        indent=2,
    ),
    encoding="utf-8",
)


print("=" * 84)
print("M3B-A DISCOVERY-ONLY PREDICTIVE ANALYSIS")
print("=" * 84)

print(
    "discovery sequences:",
    len(sequence_names),
)

print(
    "validation outcomes analyzed:",
    False,
)

print()
print("CONTINUOUS PREDICTORS")
print("-" * 84)

for predictor in (
    PREDICTORS
):
    r = summary[
        "continuous_predictors"
    ][
        predictor
    ]

    print(
        predictor
    )

    print(
        "  eligible sequences:",
        r[
            "eligible_sequences"
        ],
    )

    print(
        "  median rho:",
        r[
            "median_sequence_spearman_rho"
        ],
    )

    print(
        "  95% bootstrap CI:",
        r[
            "bootstrap_95_ci"
        ],
    )

    print(
        "  direction counts:",
        r[
            "sequence_direction_counts"
        ],
    )

    print(
        "  Holm p:",
        r[
            "holm_adjusted_p"
        ],
    )


print()
print("NATURAL BINARY CONTRASTS")
print("-" * 84)

for contrast_name in (
    CONTRASTS
):
    r = summary[
        "binary_contrasts"
    ][
        contrast_name
    ]

    print(
        contrast_name
    )

    print(
        "  eligible sequences:",
        r[
            "eligible_sequences"
        ],
    )

    print(
        "  median utility difference:",
        r[
            "median_sequence_mean_utility_difference"
        ],
    )

    print(
        "  utility 95% CI:",
        r[
            "utility_bootstrap_95_ci"
        ],
    )

    print(
        "  utility direction counts:",
        r[
            "utility_direction_counts"
        ],
    )

    print(
        "  median harm-rate difference:",
        r[
            "median_sequence_harm_rate_difference"
        ],
    )

    print(
        "  harm-rate 95% CI:",
        r[
            "harm_rate_bootstrap_95_ci"
        ],
    )

    print(
        "  harm direction counts:",
        r[
            "harm_direction_counts"
        ],
    )

    print(
        "  Holm p:",
        r[
            "holm_adjusted_p"
        ],
    )


print()
print("ARTIFACT HASHES")
print("-" * 84)

print(
    "protocol:",
    summary[
        "hashes"
    ][
        "analysis_protocol"
    ],
)

print(
    "sequence effects:",
    summary[
        "hashes"
    ][
        "sequence_effects"
    ],
)

print(
    "input dataset:",
    summary[
        "hashes"
    ][
        "input_dataset"
    ],
)

print()
print(
    "summary:",
    OUT_SUMMARY,
)

print(
    "effects:",
    OUT_EFFECTS,
)

print()
print(
    "M3B-A DISCOVERY ANALYSIS COMPLETE"
)
