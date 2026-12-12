"""EXP-039 seed-42 revised 58-sequence batch launcher.

PREPARATION ONLY.
Execution requires separate authorization and explicit invocation.
No automatic resumption or overwrite is permitted.
"""

from pathlib import Path
import hashlib
import importlib.util
import json

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]

CONTROLLER = HERE / "exp039_batch_seed42_revised58_draft.py"
CONTROLLER_SHA256 = (
    "1EA07EE5B4E71B22C54ABDB623F45FC1"
    "8186F90F1902A2DC925BFA02ACCD61DA"
)

ORCHESTRATOR = (
    HERE / "exp039_transactional_orchestrator_v6_draft.py"
)
ORCHESTRATOR_SHA256 = (
    "C7D0E4460D3A4B1EFDF175C093D97240"
    "4C8EB1BF6D9E260F6B92DADAD7897551"
)

DATA = Path(
    r"C:\Users\aminu\traffic-ctta-data\UA-DETRAC\working"
)

OUTPUT = (
    PROJECT / "experiments"
    / "milestone_3A_ctta"
    / "development"
    / "EXP-039_BATCH_seed42"
)

COMPLETED_PILOTS = {
    "MVI_20032": (
        PROJECT / "experiments"
        / "milestone_3A_ctta"
        / "development"
        / "EXP-039_REAL_PILOT_seed42"
        / "MVI_20032"
    ),
    "MVI_39851": (
        PROJECT / "experiments"
        / "milestone_3A_ctta"
        / "development"
        / "EXP-039_ZERO_UPDATE_PILOT_seed42"
        / "MVI_39851"
    ),
}

EXPECTED = {
    "MVI_20032": (437, 437),
    "MVI_39851": (1420, 0),
}


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()


def load_module(path, expected_hash, name):
    if sha256(path) != expected_hash:
        raise RuntimeError(
            f"Dependency integrity mismatch: {path.name}"
        )

    spec = importlib.util.spec_from_file_location(
        name, path
    )

    if spec is None or spec.loader is None:
        raise ImportError(path.name)

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_completed_pilots():
    for name, directory in COMPLETED_PILOTS.items():
        completion = directory / "COMPLETED.json"

        if not completion.is_file():
            raise FileNotFoundError(completion)

        record = json.loads(
            completion.read_text(encoding="utf-8-sig")
        )

        frames, updates = EXPECTED[name]

        if (
            record.get("completion_status") != "COMPLETE"
            or record.get("accounting_valid") is not True
            or record.get("evaluation_eligible") is not True
            or record.get("sequence_name") != name
            or record.get("seed") != 42
            or record.get("frame_count") != frames
            or record.get("scheduled_update_budget")
            != updates
        ):
            raise RuntimeError(
                f"Completed pilot verification failed: {name}"
            )


def prepare():
    controller = load_module(
        CONTROLLER,
        CONTROLLER_SHA256,
        "_exp039_revised58_controller",
    )

    if sha256(ORCHESTRATOR) != ORCHESTRATOR_SHA256:
        raise RuntimeError(
            "Transactional orchestrator integrity mismatch."
        )

    verify_completed_pilots()

    manifest = controller.prepare_manifest()

    if OUTPUT.exists():
        raise FileExistsError(
            "Batch output already exists. "
            "Manual inspection required; refusing resume."
        )

    if len(manifest) != 58:
        raise RuntimeError("Unexpected manifest length.")

    for entry in manifest:
        name = entry["sequence_name"]

        if name in COMPLETED_PILOTS:
            raise RuntimeError(
                f"Completed pilot included: {name}"
            )

        images = DATA / "DETRAC-Images" / name

        xml = (
            DATA / "DETRAC-Annos"
            / "Train-XML"
            / "DETRAC-Train-Annotations-XML"
            / f"{name}.xml"
        )

        if not images.is_dir() or not xml.is_file():
            raise FileNotFoundError(
                f"Missing dataset inputs: {name}"
            )

    print("BATCH_LAUNCHER_PREFLIGHT=PASS")
    print("SEQUENCES=", len(manifest))
    print("GPU_EXECUTION=False")
    print("RESULTS_MODIFIED=False")

    return manifest


def execute_batch_after_separate_authorization():
    manifest = prepare()

    orchestrator = load_module(
        ORCHESTRATOR,
        ORCHESTRATOR_SHA256,
        "_exp039_revised58_orchestrator",
    )

    OUTPUT.mkdir(parents=True, exist_ok=False)
    staging = OUTPUT / "_staging"
    staging.mkdir(exist_ok=False)

    for index, entry in enumerate(manifest, start=1):
        name = entry["sequence_name"]

        xml = (
            DATA / "DETRAC-Annos"
            / "Train-XML"
            / "DETRAC-Train-Annotations-XML"
            / f"{name}.xml"
        )

        print(
            f"STARTING_SEQUENCE={index}/58:{name}",
            flush=True,
        )

        result = orchestrator.execute_prepared_sequence_internal(
            xml_path=xml,
            prepared=entry,
            stage=staging / name,
            final_directory=OUTPUT / name,
        )

        print(
            f"COMPLETED_SEQUENCE={index}/58:{name}",
            flush=True,
        )
        print(f"COMPLETION_RECORD={result}", flush=True)

    print("REVISED_BATCH_EXECUTION_COMPLETE")


if __name__ == "__main__":
    prepare()
    print(
        "EXECUTION_DISABLED: Separate authorization "
        "required before calling the batch function."
    )
