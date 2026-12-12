"""
EXP-039 integrated execution controller.

DRAFT ONLY: real execution remains disabled.
"""

from pathlib import Path
import hashlib
import importlib.util
import json


FOLDER = Path(__file__).resolve().parent

DEPENDENCIES = {
    "bridge": (
        "exp039_runtime_bridge_v2_draft.py",
        "2A0E3DB0AA1434D7EAD01EFDAA576D7E22DD5E7F86C8B0DCC8F6A962FB34FEE0",
    ),
    "integration": (
        "exp039_execution_integration_draft.py",
        "B02BE4A9EA1206F3B720273CE0C781988EE3D59568C2B7C26F66576988C5BE51",
    ),
    "publication": (
        "exp039_safe_publication_v2_draft.py",
        "3980DFE308D2D5743968EFE63D2D6DEA0C35850C2B8CCADD12ABC58415449985",
    ),
    "accounting": (
        "exp039_sequence_accounting_draft.py",
        "D1C9C2F5948D5C52BD5E42E52E9EF8DF657623BB2AB69455D6EA7B9A02E2E97B",
    ),
}


def load_verified_dependencies():
    modules = {}

    for name, (filename, expected) in DEPENDENCIES.items():
        path = FOLDER / filename

        actual = hashlib.sha256(
            path.read_bytes()
        ).hexdigest().upper()

        if actual != expected:
            raise RuntimeError(
                f"EXP-039 dependency integrity failure: {filename}"
            )

        spec = importlib.util.spec_from_file_location(
            f"_exp039_controller_{name}",
            path,
        )

        if spec is None or spec.loader is None:
            raise ImportError(filename)

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        modules[name] = module

    return modules


def prepare_sequence(
    *,
    seed,
    sequence_name,
    chronological_frame_count,
):
    modules = load_verified_dependencies()

    return modules["integration"].prepare_verified_sequence(
        seed=seed,
        sequence_name=sequence_name,
        chronological_frame_count=chronological_frame_count,
    )


def validate_completed_sequence(
    *,
    prepared,
    counters,
):
    modules = load_verified_dependencies()

    return modules["accounting"].validate_sequence_accounting(
        prepared,
        counters,
    )


def publish_sequence(
    *,
    stage,
    final_directory,
    completion_record,
    required_artifacts,
):
    modules = load_verified_dependencies()

    return modules["publication"].publish_verified_sequence(
        stage=stage,
        final_directory=final_directory,
        completion_record=completion_record,
        required_artifacts=required_artifacts,
    )


def build_verified_runner():
    modules = load_verified_dependencies()

    return modules["bridge"].build_sequence_namespace()


def run_sequence_exp039(*args, **kwargs):
    raise NotImplementedError(
        "Real EXP-039 sequence execution remains disabled."
    )


def run_full_exp039(*args, **kwargs):
    raise NotImplementedError(
        "Real EXP-039 full execution requires authorization."
    )
