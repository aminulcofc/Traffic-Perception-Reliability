from pathlib import Path
import hashlib


TARGET = Path("scripts/run_exp037/run_exp037.py")

EXPECTED_PRE_SHA256 = (
    "8B9AABBAFFBB1D22EE02BB3A5A7A03E7"
    "B93819AFE3EE6A2BCE18DE9CF991AC03"
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)

    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one match, found {count}."
        )

    return text.replace(old, new, 1)


if not TARGET.is_file():
    raise FileNotFoundError(TARGET)

observed_pre_sha256 = sha256_file(TARGET)

if observed_pre_sha256 != EXPECTED_PRE_SHA256:
    raise RuntimeError(
        "EXP-037 runner hash mismatch before dataset-accounting "
        f"transform: {observed_pre_sha256}"
    )

text = TARGET.read_text(encoding="utf-8")


# ------------------------------------------------------------
# 1. Aggregate the D055/M3 per-sequence temporal quantities.
# ------------------------------------------------------------

anchor = """    total_adaptation_loss_count = sum(
        int(
            x[
                "adaptation"
            ][
                "adaptation_loss_count"
            ]
        )
        for x
        in sequence_summaries
    )

"""

addition = anchor + """    total_temporal_memory_refresh_frames = sum(
        int(
            x[
                "adaptation"
            ][
                "temporal_memory_refresh_frames"
            ]
        )
        for x
        in sequence_summaries
    )

    total_strict_t1_pair_frames = sum(
        int(
            x[
                "adaptation"
            ][
                "strict_t1_pair_frames"
            ]
        )
        for x
        in sequence_summaries
    )

    total_strict_t1_pair_objects = sum(
        int(
            x[
                "adaptation"
            ][
                "strict_t1_pair_objects_total"
            ]
        )
        for x
        in sequence_summaries
    )

    total_temporal_active_updates = sum(
        int(
            x[
                "adaptation"
            ][
                "temporal_active_updates"
            ]
        )
        for x
        in sequence_summaries
    )

    total_temporal_loss_count = sum(
        int(
            x[
                "adaptation"
            ][
                "temporal_loss_count"
            ]
        )
        for x
        in sequence_summaries
    )

    total_projection_applied_updates = sum(
        int(
            x[
                "adaptation"
            ][
                "projection_applied_updates"
            ]
        )
        for x
        in sequence_summaries
    )

    total_norm_bound_applied_updates = sum(
        int(
            x[
                "adaptation"
            ][
                "norm_bound_applied_updates"
            ]
        )
        for x
        in sequence_summaries
    )

"""

text = replace_once(
    text,
    anchor,
    addition,
    "M3 aggregate counters",
)


# ------------------------------------------------------------
# 2. Weighted dataset-level temporal loss.
# ------------------------------------------------------------

anchor = """    reliability_mins = [
"""

addition = """    temporal_loss_weighted_sum = sum(
        float(
            x[
                "adaptation"
            ][
                "temporal_loss_mean"
            ]
        )
        * int(
            x[
                "adaptation"
            ][
                "temporal_loss_count"
            ]
        )
        for x
        in sequence_summaries
        if (
            x[
                "adaptation"
            ][
                "temporal_loss_mean"
            ]
            is not None
        )
    )

""" + anchor

text = replace_once(
    text,
    anchor,
    addition,
    "M3 temporal weighted loss",
)


# ------------------------------------------------------------
# 3. Dataset-level D055/M3 invariants.
# ------------------------------------------------------------

anchor = """    if (
        total_forbidden_gradient_tensors
        != 0
    ):
        raise RuntimeError(
            "Dataset-level forbidden adaptive gradient detected."
        )


"""

addition = anchor + """    if (
        total_temporal_memory_refresh_frames
        != chronological_frames
    ):
        raise RuntimeError(
            "Dataset-level temporal memory refresh mismatch."
        )

    if (
        total_temporal_loss_count
        != total_temporal_active_updates
    ):
        raise RuntimeError(
            "Dataset-level temporal loss/update accounting mismatch."
        )

    if (
        total_temporal_active_updates
        > total_accepted_frames
    ):
        raise RuntimeError(
            "Dataset-level temporal updates exceed accepted frames."
        )

    if (
        total_projection_applied_updates
        > total_temporal_active_updates
        or total_norm_bound_applied_updates
        > total_temporal_active_updates
    ):
        raise RuntimeError(
            "Dataset-level M3 gradient-rule accounting mismatch."
        )

    if (
        total_strict_t1_pair_frames
        > total_temporal_memory_refresh_frames
    ):
        raise RuntimeError(
            "Dataset-level strict t-1 pair-frame accounting mismatch."
        )


"""

text = replace_once(
    text,
    anchor,
    addition,
    "M3 dataset invariants",
)


# ------------------------------------------------------------
# 4. Serialize dataset-level M3 protocol/accounting.
# ------------------------------------------------------------

anchor = """            "adaptation_loss_count":
                total_adaptation_loss_count,

            "max_nonzero_gradient_tensor_count":
"""

addition = """            "adaptation_loss_count":
                total_adaptation_loss_count,

            "temporal_memory_semantics":
                (
                    "STRICT_T_MINUS_1_REPLACE_EVERY_FRAME_"
                    "INCLUDING_REJECTED"
                ),

            "temporal_key":
                "(primary_class_id, track_id)",

            "temporal_target":
                "DETACHED_PREUPDATE_EMA_TEACHER",

            "temporal_student_view":
                "SAME_M2_PHOTOMETRIC_STUDENT_FORWARD",

            "temporal_objective":
                "BERNOULLI_JS_ALL_4_SOURCE_SCORE_CHANNELS",

            "gradient_combination":
                (
                    "GLOBAL_M2_ANCHORED_CONFLICT_PROJECTION_"
                    "WITH_NORM_BOUNDING"
                ),

            "gradient_space_parameter_count":
                EXPECTED_TRAINABLE_PARAMS,

            "temporal_memory_refresh_frames":
                total_temporal_memory_refresh_frames,

            "strict_t1_pair_frames":
                total_strict_t1_pair_frames,

            "strict_t1_pair_objects_total":
                total_strict_t1_pair_objects,

            "temporal_active_updates":
                total_temporal_active_updates,

            "accepted_without_temporal_pair_updates":
                (
                    total_accepted_frames
                    - total_temporal_active_updates
                ),

            "temporal_loss_mean":
                (
                    temporal_loss_weighted_sum
                    / total_temporal_loss_count
                    if total_temporal_loss_count > 0
                    else None
                ),

            "temporal_loss_count":
                total_temporal_loss_count,

            "projection_applied_updates":
                total_projection_applied_updates,

            "norm_bound_applied_updates":
                total_norm_bound_applied_updates,

            "max_nonzero_gradient_tensor_count":
"""

text = replace_once(
    text,
    anchor,
    addition,
    "M3 final accounting serialization",
)


# ------------------------------------------------------------
# 5. Static structural guards.
# ------------------------------------------------------------

required_fragments = (
    "total_temporal_memory_refresh_frames = sum(",
    "total_strict_t1_pair_frames = sum(",
    "total_strict_t1_pair_objects = sum(",
    "total_temporal_active_updates = sum(",
    "total_temporal_loss_count = sum(",
    "total_projection_applied_updates = sum(",
    "total_norm_bound_applied_updates = sum(",
    "temporal_loss_weighted_sum = sum(",
    "Dataset-level temporal memory refresh mismatch.",
    "Dataset-level temporal loss/update accounting mismatch.",
    "Dataset-level temporal updates exceed accepted frames.",
    "Dataset-level M3 gradient-rule accounting mismatch.",
    "Dataset-level strict t-1 pair-frame accounting mismatch.",
    '"temporal_memory_semantics":',
    '"temporal_objective":',
    '"gradient_combination":',
)

for fragment in required_fragments:
    if fragment not in text:
        raise RuntimeError(
            f"Required M3 dataset-accounting fragment missing: "
            f"{fragment}"
        )


# Each aggregate variable must have one definition and later use(s).
aggregate_definitions = (
    "total_temporal_memory_refresh_frames = sum(",
    "total_strict_t1_pair_frames = sum(",
    "total_strict_t1_pair_objects = sum(",
    "total_temporal_active_updates = sum(",
    "total_temporal_loss_count = sum(",
    "total_projection_applied_updates = sum(",
    "total_norm_bound_applied_updates = sum(",
    "temporal_loss_weighted_sum = sum(",
)

for definition in aggregate_definitions:
    if text.count(definition) != 1:
        raise RuntimeError(
            f"Unexpected aggregate-definition count for {definition!r}: "
            f"{text.count(definition)}"
        )


# Guard against accidental modification of core scientific functions.
if text.count("def adapt_current_frame(") != 1:
    raise RuntimeError(
        "Unexpected adapt_current_frame definition count."
    )

if text.count("def run_sequence(") != 1:
    raise RuntimeError(
        "Unexpected run_sequence definition count."
    )

if text.count("def run_full(") != 1:
    raise RuntimeError(
        "Unexpected run_full definition count."
    )


TARGET.write_text(
    text,
    encoding="utf-8",
    newline="\n",
)

post_sha256 = sha256_file(TARGET)

if post_sha256 == observed_pre_sha256:
    raise RuntimeError(
        "Dataset-accounting transform produced no runner change."
    )

print("M3_DATASET_ACCOUNTING_TRANSFORM_CREATED=PASS")
print(f"TARGET={TARGET}")
print(f"PRE_DATASET_ACCOUNTING_SHA256={observed_pre_sha256}")
print(f"POST_DATASET_ACCOUNTING_SHA256={post_sha256}")