"""EXP-039 frozen multi-seed replication launcher.

Supports frozen random-control schedules for seeds 43 and 44.

PREPARATION ONLY when executed directly.
GPU execution requires explicit invocation of
execute_seed_after_separate_authorization(seed).

No schedule generation, automatic resume, or overwrite is permitted.
"""

from pathlib import Path
import hashlib
import importlib.util
import json

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]

DEVELOPMENT = (
    PROJECT
    / "experiments"
    / "milestone_3A_ctta"
    / "development"
)

DATA = Path(
    r"C:\Users\aminu\traffic-ctta-data\UA-DETRAC\working"
)

SCHEDULES = {
    43: (
        DEVELOPMENT
        / "EXP-039_PREP_schedules"
        / "schedule_seed_43.json"
    ),
    44: (
        DEVELOPMENT
        / "EXP-039_PREP_schedules"
        / "schedule_seed_44.json"
    ),
}

SCHEDULE_HASHES = {
    43: (
        "07E37AD2DBD5DD5ABFCAD4168EA38971"
        "DF6E1F34B8FFFC665D2EEF75F63550D8"
    ),
    44: (
        "58441E40C458087480AF8660E215E652"
        "FF496CC66070F6CB637B8D65D5A2F8BD"
    ),
}

OUTPUTS = {
    43: DEVELOPMENT / "EXP-039_BATCH_seed43",
    44: DEVELOPMENT / "EXP-039_BATCH_seed44",
}

ORCHESTRATOR = (
    HERE / "exp039_transactional_orchestrator_v6_draft.py"
)

ORCHESTRATOR_SHA256 = (
    "C7D0E4460D3A4B1EFDF175C093D97240"
    "4C8EB1BF6D9E260F6B92DADAD7897551"
)

EXPECTED_SEQUENCES = 60
EXPECTED_FRAMES = 83791
EXPECTED_UPDATES = 50683

EXPECTED_ZERO_BUDGET = {
    "MVI_39851",
    "MVI_63525",
}


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def load_orchestrator():
    actual = sha256(ORCHESTRATOR)

    if actual != ORCHESTRATOR_SHA256:
        raise RuntimeError(
            "Transactional orchestrator integrity mismatch."
        )

    spec = importlib.util.spec_from_file_location(
        "_exp039_replication_orchestrator",
        ORCHESTRATOR,
    )

    if spec is None or spec.loader is None:
        raise ImportError(ORCHESTRATOR.name)

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_seed(seed):
    if seed not in SCHEDULES:
        raise ValueError(
            f"Unsupported replication seed: {seed}"
        )

    schedule_path = SCHEDULES[seed]
    output = OUTPUTS[seed]

    if not schedule_path.is_file():
        raise FileNotFoundError(schedule_path)

    actual_hash = sha256(schedule_path)

    if actual_hash != SCHEDULE_HASHES[seed]:
        raise RuntimeError(
            f"Frozen schedule integrity mismatch: seed {seed}"
        )

    if sha256(ORCHESTRATOR) != ORCHESTRATOR_SHA256:
        raise RuntimeError(
            "Transactional orchestrator integrity mismatch."
        )

    if output.exists():
        raise FileExistsError(
            "Replication output already exists. "
            "Manual inspection required; refusing resume: "
            + str(output)
        )

    schedule = json.loads(
        schedule_path.read_text(encoding="utf-8-sig")
    )

    if schedule.get("seed") != seed:
        raise RuntimeError("Schedule seed mismatch.")

    if schedule.get("total_sequences") != EXPECTED_SEQUENCES:
        raise RuntimeError(
            "Frozen schedule sequence total mismatch."
        )

    entries = schedule.get("sequences")

    if not isinstance(entries, list):
        raise RuntimeError(
            "Frozen schedule sequences field is invalid."
        )

    if len(entries) != EXPECTED_SEQUENCES:
        raise RuntimeError(
            "Frozen schedule entry count mismatch."
        )

    manifest = []
    seen = set()

    for entry in entries:
        name = entry["sequence_name"]
        frames = int(entry["frame_count"])
        updates = int(entry["historical_update_budget"])
        selected = list(entry["selected_frame_indices"])

        if name in seen:
            raise RuntimeError(
                f"Duplicate sequence: {name}"
            )
        seen.add(name)

        if (
            updates < 0
            or updates > frames
            or len(selected) != updates
            or selected != sorted(set(selected))
            or any(
                type(i) is not int
                or i < 0
                or i >= frames
                for i in selected
            )
        ):
            raise RuntimeError(
                f"Invalid frozen schedule: {name}"
            )

        images = DATA / "DETRAC-Images" / name

        xml = (
            DATA
            / "DETRAC-Annos"
            / "Train-XML"
            / "DETRAC-Train-Annotations-XML"
            / f"{name}.xml"
        )

        if not images.is_dir() or not xml.is_file():
            raise FileNotFoundError(
                f"Missing dataset inputs: {name}"
            )

        actual_images = sum(
            p.is_file()
            and p.suffix.lower()
            in {".jpg", ".jpeg", ".png"}
            for p in images.iterdir()
        )

        if actual_images != frames:
            raise RuntimeError(
                f"Image-count mismatch: {name}: "
                f"expected={frames} actual={actual_images}"
            )

        manifest.append({
            "sequence_name": name,
            "seed": seed,
            "frame_count": frames,
            "historical_update_budget": updates,
            "scheduled_frames": frozenset(selected),
        })

    total_frames = sum(
        x["frame_count"] for x in manifest
    )

    total_updates = sum(
        x["historical_update_budget"]
        for x in manifest
    )

    zero_budget = {
        x["sequence_name"]
        for x in manifest
        if x["historical_update_budget"] == 0
    }

    if len(seen) != EXPECTED_SEQUENCES:
        raise RuntimeError(
            "Unique sequence count mismatch."
        )

    if total_frames != EXPECTED_FRAMES:
        raise RuntimeError(
            "Total frame count mismatch."
        )

    if total_updates != EXPECTED_UPDATES:
        raise RuntimeError(
            "Total update budget mismatch."
        )

    if zero_budget != EXPECTED_ZERO_BUDGET:
        raise RuntimeError(
            "Zero-budget sequence set mismatch."
        )

    if schedule.get("total_frames") != EXPECTED_FRAMES:
        raise RuntimeError(
            "Schedule metadata frame total mismatch."
        )

    if (
        schedule.get("total_scheduled_updates")
        != EXPECTED_UPDATES
    ):
        raise RuntimeError(
            "Schedule metadata update total mismatch."
        )

    print(
        f"=== EXP-039 REPLICATION PREPARATION: "
        f"SEED {seed} ==="
    )
    print("SCHEDULE_SHA256=", actual_hash)
    print("SEQUENCES=", len(manifest))
    print("TOTAL_FRAMES=", total_frames)
    print("TOTAL_UPDATES=", total_updates)
    print(
        "ZERO_BUDGET_SEQUENCES=",
        ",".join(sorted(zero_budget)),
    )
    print("OUTPUT=", output)
    print("VALIDATION_STATUS=PASS")
    print("GPU_EXECUTION=False")
    print("RESULTS_MODIFIED=False")

    return manifest


def execute_seed_after_separate_authorization(seed):
    manifest = prepare_seed(seed)
    output = OUTPUTS[seed]

    orchestrator = load_orchestrator()

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    staging = output / "_staging"
    staging.mkdir(exist_ok=False)

    for index, entry in enumerate(
        manifest,
        start=1,
    ):
        name = entry["sequence_name"]

        xml = (
            DATA
            / "DETRAC-Annos"
            / "Train-XML"
            / "DETRAC-Train-Annotations-XML"
            / f"{name}.xml"
        )

        print(
            f"STARTING_SEQUENCE="
            f"{index}/{EXPECTED_SEQUENCES}:{name}",
            flush=True,
        )

        result = (
            orchestrator
            .execute_prepared_sequence_internal(
                xml_path=xml,
                prepared=entry,
                stage=staging / name,
                final_directory=output / name,
            )
        )

        print(
            f"COMPLETED_SEQUENCE="
            f"{index}/{EXPECTED_SEQUENCES}:{name}",
            flush=True,
        )

        print(
            f"COMPLETION_RECORD={result}",
            flush=True,
        )

    print(
        f"EXP039_SEED{seed}_EXECUTION_COMPLETE",
        flush=True,
    )


if __name__ == "__main__":
    for seed in (43, 44):
        prepare_seed(seed)

    print(
        "EXECUTION_DISABLED: Separate authorization "
        "required before calling a seed execution function."
    )
