"""EXP-039 zero-update pilot launcher.

PREPARATION ONLY. GPU execution requires separate authorization.

Sequence: MVI_39851
Seed: 42
Frames: 1420
Scheduled updates: 0
Dataset: UA-DETRAC Train only
"""

from pathlib import Path
import hashlib
import importlib.util
import json

PROJECT = Path(__file__).resolve().parents[2]

SEQUENCE = "MVI_39851"
SEED = 42
EXPECTED_FRAMES = 1420
EXPECTED_UPDATES = 0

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
    / "exp039_transactional_orchestrator_v6_draft.py"
)

EXPECTED_ORCHESTRATOR_SHA256 = (
    "C7D0E4460D3A4B1EFDF175C093D97240"
    "4C8EB1BF6D9E260F6B92DADAD7897551"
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
    / "EXP-039_ZERO_UPDATE_PILOT_seed42"
)

STAGE = OUTPUT / "_staging" / SEQUENCE
FINAL = OUTPUT / SEQUENCE


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def prepare():
    if sha256(SCHEDULE) != EXPECTED_SCHEDULE_SHA256:
        raise RuntimeError("Frozen schedule integrity failure.")

    if sha256(ORCHESTRATOR) != EXPECTED_ORCHESTRATOR_SHA256:
        raise RuntimeError("Orchestrator integrity failure.")

    schedule = json.loads(
        SCHEDULE.read_text(encoding="utf-8-sig")
    )

    if schedule["seed"] != SEED:
        raise RuntimeError("Incorrect schedule seed.")

    matches = [
        item for item in schedule["sequences"]
        if item["sequence_name"] == SEQUENCE
    ]

    if len(matches) != 1:
        raise RuntimeError("Sequence must occur exactly once.")

    record = matches[0]
    selected = record["selected_frame_indices"]

    if (
        record["frame_count"] != EXPECTED_FRAMES
        or record["historical_update_budget"]
        != EXPECTED_UPDATES
        or selected != []
    ):
        raise RuntimeError(
            "Zero-update pilot schedule mismatch."
        )

    if not IMAGES.is_dir():
        raise FileNotFoundError(IMAGES)

    actual_images = [
        path for path in IMAGES.iterdir()
        if path.is_file()
        and path.suffix.lower() in {
            ".jpg", ".jpeg", ".png"
        }
    ]

    if len(actual_images) != EXPECTED_FRAMES:
        raise RuntimeError("Pilot image-count mismatch.")

    if not XML.is_file():
        raise FileNotFoundError(XML)

    if OUTPUT.exists():
        raise FileExistsError(
            "Zero-update pilot output already exists; "
            "manual inspection required."
        )

    return {
        "sequence_name": SEQUENCE,
        "seed": SEED,
        "frame_count": EXPECTED_FRAMES,
        "historical_update_budget": EXPECTED_UPDATES,
        "scheduled_frames": frozenset(),
    }


def run_single_zero_update_pilot():
    prepared = prepare()

    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / "_staging").mkdir(exist_ok=False)

    spec = importlib.util.spec_from_file_location(
        "_exp039_zero_update_orchestrator",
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
        "Zero-update pilot launcher prepared. "
        "GPU execution requires separate authorization."
    )
