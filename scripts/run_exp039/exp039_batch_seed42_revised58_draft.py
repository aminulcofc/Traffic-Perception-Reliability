"""EXP-039 revised seed-42 batch controller.

VALIDATION ONLY.
Excludes two separately completed pilots.
Does not execute GPU experiments or modify results.
"""

from pathlib import Path
import hashlib
import importlib.util

HERE = Path(__file__).resolve().parent

ORIGINAL_CONTROLLER = (
    HERE / "exp039_batch_seed42_controller_draft.py"
)

EXPECTED_CONTROLLER_SHA256 = (
    "8575226233FFC1A15ABAF5F5E49AC4A6A"
    "45CDFBA15269FFD025A72B05453C432"
)

EXCLUDED = frozenset({
    "MVI_20032",
    "MVI_39851",
})

EXPECTED_SEQUENCES = 58
EXPECTED_FRAMES = 81934
EXPECTED_UPDATES = 50246


def prepare_manifest():
    actual = hashlib.sha256(
        ORIGINAL_CONTROLLER.read_bytes()
    ).hexdigest().upper()

    if actual != EXPECTED_CONTROLLER_SHA256:
        raise RuntimeError(
            "Original batch controller integrity mismatch."
        )

    spec = importlib.util.spec_from_file_location(
        "_exp039_original_batch_controller",
        ORIGINAL_CONTROLLER,
    )

    if spec is None or spec.loader is None:
        raise ImportError(ORIGINAL_CONTROLLER.name)

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    original = module.prepare_manifest()

    original_names = [
        item["sequence_name"] for item in original
    ]

    if len(original_names) != 59:
        raise RuntimeError("Original manifest count mismatch.")

    if len(set(original_names)) != 59:
        raise RuntimeError("Duplicate original manifest entries.")

    if "MVI_20032" in original_names:
        raise RuntimeError(
            "Original completed pilot unexpectedly included."
        )

    if original_names.count("MVI_39851") != 1:
        raise RuntimeError(
            "Zero-update pilot must occur exactly once."
        )

    revised = [
        item for item in original
        if item["sequence_name"] not in EXCLUDED
    ]

    names = [
        item["sequence_name"] for item in revised
    ]

    frames = sum(
        item["frame_count"] for item in revised
    )

    updates = sum(
        item["historical_update_budget"]
        for item in revised
    )

    zero_budget = sorted(
        item["sequence_name"]
        for item in revised
        if item["historical_update_budget"] == 0
    )

    if len(revised) != EXPECTED_SEQUENCES:
        raise RuntimeError("Revised sequence count mismatch.")

    if len(set(names)) != EXPECTED_SEQUENCES:
        raise RuntimeError("Duplicate revised sequences.")

    if any(name in EXCLUDED for name in names):
        raise RuntimeError("Completed pilot included.")

    if frames != EXPECTED_FRAMES:
        raise RuntimeError("Revised frame total mismatch.")

    if updates != EXPECTED_UPDATES:
        raise RuntimeError("Revised update total mismatch.")

    if zero_budget != ["MVI_63525"]:
        raise RuntimeError("Unexpected zero-budget sequences.")

    for item in revised:
        if item["seed"] != 42:
            raise RuntimeError("Unexpected seed.")

        if len(item["scheduled_frames"]) != (
            item["historical_update_budget"]
        ):
            raise RuntimeError(
                "Scheduled-frame count mismatch."
            )

    print("=== EXP-039 REVISED BATCH PREPARATION ===")
    print("SEED=42")
    print("EXCLUDED_PILOTS=", ",".join(sorted(EXCLUDED)))
    print("REMAINING_SEQUENCES=", len(revised))
    print("REMAINING_FRAMES=", frames)
    print("REMAINING_UPDATES=", updates)
    print("ZERO_BUDGET_SEQUENCES=", ",".join(zero_budget))
    print("NEXT_SEQUENCE=", revised[0]["sequence_name"])
    print("VALIDATION_STATUS=PASS")
    print("GPU_EXECUTION=False")
    print("RESULTS_MODIFIED=False")

    return revised


def run_sequence(*args, **kwargs):
    raise PermissionError(
        "Revised batch GPU execution is not authorized."
    )


def run_batch(*args, **kwargs):
    raise PermissionError(
        "Revised batch GPU execution is not authorized."
    )


if __name__ == "__main__":
    prepare_manifest()
