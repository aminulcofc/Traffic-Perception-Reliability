"""
EXP-039 isolated execution-integration draft.

DRAFT ONLY. No real experiment execution is authorized.
The sequence executor and full runner remain disabled.

Frozen EXP-037 and existing EXP-039 drafts must not be modified.
"""

from pathlib import Path
import hashlib
import importlib.util
import json
import os
import shutil
import uuid


MODULE_DIR = Path(__file__).resolve().parent

EXPECTED_HASHES = {
    "exp039_integrated_runner_v4_draft.py":
        "2A7D394FF371DBB0A938752C853D84C15FD54A3A7169351B756827C608F53DC9",
    "exp039_runner_integration_v4_draft.py":
        "0C05A9D4F075CC4800DC275D84B2C19FAD6C4DC5521600C140B30A40D34FF584",
    "adaptation_function_draft.py":
        "81DC1E8A04E00ED0DF75B249FF252FDB7028D34C6CC5BC496A83A88652943BB9",
}


def verify_dependencies():
    for filename, expected in EXPECTED_HASHES.items():
        path = MODULE_DIR / filename
        actual = hashlib.sha256(
            path.read_bytes()
        ).hexdigest().upper()

        if actual != expected:
            raise RuntimeError(
                f"EXP-039 dependency integrity failure: {filename}"
            )

    return True


def load_verified_module(filename, module_name):
    verify_dependencies()

    path = MODULE_DIR / filename

    spec = importlib.util.spec_from_file_location(
        module_name,
        path,
    )

    if spec is None or spec.loader is None:
        raise ImportError(filename)

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def prepare_verified_sequence(
    *,
    seed,
    sequence_name,
    chronological_frame_count,
):
    schedule = load_verified_module(
        "exp039_runner_integration_v4_draft.py",
        "_exp039_verified_schedule",
    )

    prepared = schedule.prepare_exp039_sequence(
        seed,
        sequence_name,
        chronological_frame_count,
    )

    if type(prepared) is not dict:
        raise TypeError("Invalid verified schedule.")

    selected = prepared["scheduled_frames"]

    if type(selected) is not frozenset:
        raise TypeError("Invalid scheduled-frame set.")

    budget = prepared.get(
        "historical_update_budget",
        len(selected),
    )

    if type(budget) is not int or budget != len(selected):
        raise ValueError("Invalid historical update budget.")

    result = dict(prepared)

    result["seed"] = seed
    result["sequence_name"] = sequence_name
    result["frame_count"] = chronological_frame_count
    result["historical_update_budget"] = budget

    return result


def create_sequence_staging_directory(
    *,
    output_root,
    seed,
    sequence_name,
):
    """
    Create a fresh private staging directory.

    This function does not run adaptation or publish results.
    """
    output_root = Path(output_root).resolve()

    if not output_root.exists():
        raise FileNotFoundError(output_root)

    if not output_root.is_dir():
        raise NotADirectoryError(output_root)

    if not sequence_name or Path(sequence_name).name != sequence_name:
        raise ValueError("Invalid sequence name.")

    stage_root = output_root / "_staging"
    stage_root.mkdir(exist_ok=True)

    stage = stage_root / (
        f"seed_{seed}_{sequence_name}_{uuid.uuid4().hex}"
    )

    stage.mkdir(exist_ok=False)

    return stage


def discard_failed_sequence(stage):
    """
    Discard an incomplete provisional sequence.

    Caller must additionally reset model, optimizer, EMA teacher,
    tracker and temporal memory before retrying.
    """
    stage = Path(stage).resolve()

    if stage.parent.name != "_staging":
        raise ValueError("Refusing to delete a non-staging path.")

    if stage.exists():
        shutil.rmtree(stage)


def publish_completed_sequence(
    *,
    stage,
    final_directory,
    completion_record,
):
    """
    Publish only after successful sequence-level validation.

    A completion marker is written last. This function must only
    receive outputs from a verified, fully completed sequence.
    """
    stage = Path(stage).resolve()
    final_directory = Path(final_directory).resolve()

    if stage.parent.name != "_staging":
        raise ValueError("Invalid staging directory.")

    if not stage.is_dir():
        raise FileNotFoundError(stage)

    if final_directory.exists():
        raise FileExistsError(final_directory)

    if completion_record.get("completion_status") != "COMPLETE":
        raise ValueError("Sequence is not complete.")

    if completion_record.get("evaluation_eligible") is not True:
        raise ValueError("Sequence is not evaluation-eligible.")

    if final_directory.parent != stage.parent.parent:
        raise ValueError("Final directory must share the output root.")

    stage.rename(final_directory)

    marker = final_directory / "COMPLETED.json"

    with marker.open("x", encoding="utf-8") as stream:
        json.dump(
            completion_record,
            stream,
            sort_keys=True,
            indent=2,
        )

    return marker


def run_sequence_exp039(*args, **kwargs):
    raise NotImplementedError(
        "EXP-039 execution is disabled pending integration validation."
    )


def run_full_exp039(*args, **kwargs):
    raise NotImplementedError(
        "EXP-039 full execution requires explicit authorization."
    )
