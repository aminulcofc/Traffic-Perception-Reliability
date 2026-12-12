"""EXP-039 seed-42 batch preparation. Validation only; no GPU execution."""

from pathlib import Path
import hashlib
import json

PROJECT = Path(__file__).resolve().parents[2]
DEVELOPMENT = PROJECT / "experiments/milestone_3A_ctta/development"
SCHEDULE = DEVELOPMENT / "EXP-039_PREP_schedules/schedule_seed_42.json"
PILOT = DEVELOPMENT / "EXP-039_REAL_PILOT_seed42/MVI_20032"
OUTPUT = DEVELOPMENT / "EXP-039_BATCH_seed42"

EXPECTED_SCHEDULE_SHA256 = (
    "01644267169C50A8638F7033F5BEAB5D"
    "17CD9C0627B9309ACEC27CC40C5804A9"
)

ORCHESTRATOR = (
    PROJECT / "scripts/run_exp039"
    / "exp039_transactional_orchestrator_v6_draft.py"
)

EXPECTED_ORCHESTRATOR_SHA256 = (
    "C7D0E4460D3A4B1EFDF175C093D97240"
    "4C8EB1BF6D9E260F6B92DADAD7897551"
)

DATA = Path(r"C:\Users\aminu\traffic-ctta-data\UA-DETRAC\working")
IMAGES = DATA / "DETRAC-Images"
XML = (
    DATA / "DETRAC-Annos/Train-XML"
    / "DETRAC-Train-Annotations-XML"
)

PILOT_HASHES = {
    "detection.json": "25B0CF1666222C49980DB1E2C023808281F5436A18BC1812DEEBF8CA2AC7FA9F",
    "tracking.json": "61C5A1500589E951B748D12657FA5E874760391D3BF8459A9918A8B52C932986",
    "summary.json": "E687E66FF911538FEA57BB16371977C1A035FB1E39BBB60BD084042966F31BF6",
    "tracking_metrics.json": "C8C222257B5B4875F40B65E926A248FA884BE31EEBF966A92FEE18A701D6075D",
    "accounting.json": "256013E1698339F41FFBD735727B1AF36DAA4571136BD31DC66B10C65DD9D2C9",
    "COMPLETED.json": "0D211FEF43133B1058752C6D8C2071241C2A91699F174E838DB80637F06F7D6B",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def validate():
    errors = []

    for path, expected in (
        (SCHEDULE, EXPECTED_SCHEDULE_SHA256),
        (ORCHESTRATOR, EXPECTED_ORCHESTRATOR_SHA256),
    ):
        if not path.is_file() or sha256(path) != expected:
            errors.append(f"Integrity failure: {path}")

    for filename, expected in PILOT_HASHES.items():
        path = PILOT / filename
        if not path.is_file() or sha256(path) != expected:
            errors.append(f"Pilot integrity failure: {filename}")

    if errors:
        raise RuntimeError("\n".join(errors))

    schedule = json.loads(SCHEDULE.read_text(encoding="utf-8"))

    if schedule["seed"] != 42 or schedule["total_sequences"] != 60:
        raise RuntimeError("Unexpected frozen schedule.")

    if OUTPUT.exists():
        raise FileExistsError(
            "Batch output already exists; inspect before proceeding: "
            + str(OUTPUT)
        )

    seen = set()
    total_frames = 0
    total_updates = 0

    for entry in schedule["sequences"]:
        name = entry["sequence_name"]
        frames = entry["frame_count"]
        updates = entry["historical_update_budget"]
        selected = entry["selected_frame_indices"]

        if name in seen:
            errors.append(f"Duplicate sequence: {name}")
        seen.add(name)

        if (
            updates < 0
            or updates > frames
            or len(selected) != updates
            or selected != sorted(set(selected))
            or any(type(i) is not int or i < 0 or i >= frames for i in selected)
        ):
            errors.append(f"Invalid schedule: {name}")

        image_dir = IMAGES / name
        annotation = XML / f"{name}.xml"

        if not image_dir.is_dir() or not annotation.is_file():
            errors.append(f"Missing dataset inputs: {name}")
        else:
            actual = sum(
                p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                for p in image_dir.iterdir()
            )
            if actual != frames:
                errors.append(f"Image-count mismatch: {name}")

        total_frames += frames
        total_updates += updates

    if (
        len(seen) != 60
        or total_frames != schedule["total_frames"]
        or total_updates != schedule["total_scheduled_updates"]
        or "MVI_20032" not in seen
    ):
        errors.append("Global schedule mismatch.")

    print("=== EXP-039 BATCH PREPARATION ===")
    print("SEQUENCES:", len(seen))
    print("TOTAL_FRAMES:", total_frames)
    print("TOTAL_UPDATES:", total_updates)
    print("COMPLETED_PILOT_PRESERVED:", not any(
        "Pilot integrity" in error for error in errors
    ))
    print("BATCH_OUTPUT_EXISTS:", OUTPUT.exists())
    print("ERRORS:", len(errors))

    for error in errors:
        print("ERROR:", error)

    print("VALIDATION_STATUS:", "PASS" if not errors else "FAIL")
    print("GPU_EXECUTION=False")
    print("RESULTS_MODIFIED=False")

    if errors:
        raise RuntimeError("Batch preparation validation failed.")


if __name__ == "__main__":
    validate()
