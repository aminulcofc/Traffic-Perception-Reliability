
"""Authorized EXP-039 single-sequence Train pilot launcher.

Scope:
    Sequence: MVI_20032
    Seed: 42
    Frames: 437
    Scheduled updates: 437

No other sequence, seed, or dataset split is permitted.
"""

from pathlib import Path
import hashlib
import importlib.util
import json

PROJECT = Path(__file__).resolve().parents[2]

SEQUENCE = "MVI_20032"
SEED = 42
EXPECTED_FRAMES = 437
EXPECTED_UPDATES = 437

SCHEDULE = (
    PROJECT / "experiments"
    / "milestone_3A_ctta"
    / "development"
    / "EXP-039_PREP_schedules"
    / "schedule_seed_42.json"
)

EXPECTED_SCHEDULE_SHA256 = (
    "01644267169C50A8638F7033F5BEAB5D"
    "17CD9C0627B9309ACEC27CC40C5804A9"
)

ORCHESTRATOR = (
    PROJECT / "scripts"
    / "run_exp039"
    / "exp039_transactional_orchestrator_v4_draft.py"
)

EXPECTED_ORCHESTRATOR_SHA256 = (
    "D7CBD2A8172E32F664006F381052A4C7"
    "D3D3809E397B93E4AF1172D152437820"
)

DATA = Path(
    r"C:\Users\aminu\traffic-ctta-data\UA-DETRAC\working"
)

XML = (
    DATA / "DETRAC-Annos"
    / "Train-XML"
    / "DETRAC-Train-Annotations-XML"
    / (SEQUENCE + ".xml")
)

IMAGES = DATA / "DETRAC-Images" / SEQUENCE

OUTPUT = (
    PROJECT / "experiments"
    / "milestone_3A_ctta"
    / "development"
    / "EXP-039_REAL_PILOT_seed42"
)

STAGE = OUTPUT / "_staging" / SEQUENCE
FINAL = OUTPUT / SEQUENCE


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def prepare():
    if sha256(SCHEDULE) != EXPECTED_SCHEDULE_SHA256:
        raise RuntimeError("Frozen schedule integrity failure.")

    if sha256(ORCHESTRATOR) != EXPECTED_ORCHESTRATOR_SHA256:
        raise RuntimeError("Orchestrator integrity failure.")

    schedule = json.loads(
        SCHEDULE.read_text(encoding="utf-8")
    )

    sequences = schedule["sequences"]

    if isinstance(sequences, dict):
        record = sequences[SEQUENCE]
    else:
        record = next(
            item for item in sequences
            if item["sequence_name"] == SEQUENCE
        )

    if (
        record["frame_count"] != EXPECTED_FRAMES
        or record["historical_update_budget"]
        != EXPECTED_UPDATES
    ):
        raise RuntimeError("Pilot schedule mismatch.")

    selected = record["selected_frame_indices"]

    if len(selected) != EXPECTED_UPDATES:
        raise RuntimeError("Invalid selected-frame count.")

    if set(selected) != set(range(EXPECTED_FRAMES)):
        raise RuntimeError("Unexpected pilot schedule membership.")

    actual_images = [
        path for path in IMAGES.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    if len(actual_images) != EXPECTED_FRAMES:
        raise RuntimeError("Pilot image-count mismatch.")

    if not XML.is_file():
        raise FileNotFoundError(XML)

    if STAGE.exists() or FINAL.exists():
        raise FileExistsError(
            "Existing pilot output; refusing overwrite."
        )

    return {
        "sequence_name": SEQUENCE,
        "seed": SEED,
        "frame_count": EXPECTED_FRAMES,
        "historical_update_budget": EXPECTED_UPDATES,
        "scheduled_frames": frozenset(selected),
    }


def run_authorized_single_pilot():
    prepared = prepare()

    # The transactional orchestrator requires an existing
    # staging parent. Create only this pilot's directories.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "_staging").mkdir(exist_ok=True)

    spec = importlib.util.spec_from_file_location(
        "_exp039_authorized_pilot",
        ORCHESTRATOR,
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.execute_prepared_sequence_internal(
        xml_path=XML,
        prepared=prepared,
        stage=STAGE,
        final_directory=FINAL,
    )


if __name__ == "__main__":
    raise SystemExit(
        "Launcher prepared. Real execution requires "
        "the separately reviewed invocation."
    )
