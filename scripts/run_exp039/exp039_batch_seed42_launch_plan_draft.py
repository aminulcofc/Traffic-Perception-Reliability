"""
EXP-039 seed-42 batch launch plan.

VALIDATION ONLY.
No GPU execution, directory creation, or result publication.
"""

from pathlib import Path
import hashlib
import importlib.util

HERE = Path(__file__).resolve().parent

CONTROLLER = HERE / "exp039_batch_seed42_controller_draft.py"
CONTROLLER_SHA256 = (
    "8575226233FFC1A15ABAF5F5E49AC4A6A"
    "45CDFBA15269FFD025A72B05453C432"
)

DATA_ROOT = Path(
    r"C:\Users\aminu\traffic-ctta-data\UA-DETRAC\working"
)

OUTPUT_ROOT = Path(
    "experiments/milestone_3A_ctta/development/"
    "EXP-039_BATCH_seed42"
)


def validate_launch_plan():
    actual = hashlib.sha256(
        CONTROLLER.read_bytes()
    ).hexdigest().upper()

    if actual != CONTROLLER_SHA256:
        raise RuntimeError("Batch controller hash mismatch")

    spec = importlib.util.spec_from_file_location(
        "_exp039_verified_controller",
        CONTROLLER,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    manifest = module.prepare_manifest()

    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            "Batch output already exists; manual inspection required"
        )

    seen = set()
    zero_budget = []

    for entry in manifest:
        name = entry["sequence_name"]

        if name in seen or name == "MVI_20032":
            raise RuntimeError(f"Invalid sequence: {name}")

        seen.add(name)

        images = DATA_ROOT / "DETRAC-Images" / name
        xml = (
            DATA_ROOT
            / "DETRAC-Annos"
            / "Train-XML"
            / "DETRAC-Train-Annotations-XML"
            / f"{name}.xml"
        )

        stage = OUTPUT_ROOT / "_staging" / name
        final = OUTPUT_ROOT / name

        if not images.is_dir() or not xml.is_file():
            raise FileNotFoundError(
                f"Missing dataset inputs: {name}"
            )

        if stage.exists() or final.exists():
            raise FileExistsError(
                f"Existing output destination: {name}"
            )

        if entry["historical_update_budget"] == 0:
            zero_budget.append(name)

    if len(seen) != 59:
        raise RuntimeError("Expected 59 unique sequences")

    if sorted(zero_budget) != [
        "MVI_39851",
        "MVI_63525",
    ]:
        raise RuntimeError("Unexpected zero-budget sequences")

    print("LAUNCH_PLAN_STATUS=PASS")
    print("SEQUENCES=", len(seen))
    print("ZERO_BUDGET=", ",".join(sorted(zero_budget)))
    print("DATASET_INPUTS=PASS")
    print("OUTPUT_DESTINATIONS=PASS")
    print("GPU_EXECUTION=False")
    print("RESULTS_MODIFIED=False")


def run_batch(*args, **kwargs):
    raise PermissionError(
        "Batch GPU execution is not authorized"
    )


if __name__ == "__main__":
    validate_launch_plan()
