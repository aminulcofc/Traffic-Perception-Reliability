"""
Isolated EXP-039 SHA-verified stable runtime-contract loader.

Draft only. Does not execute adaptation or enable the runner.
"""

from pathlib import Path
import hashlib
import importlib.util

EXPECTED_SHA256 = (
    "31D0844C8590750F8F9F00E7DEA4F9A8"
    "F9B2747294861B601EA111B3BB1BFF0B"
)

_cached_module = None


def load_stable_runtime_contract():
    global _cached_module

    path = (
        Path(__file__).resolve().parent
        / "exp039_runtime_abort_contract_v2_draft.py"
    )

    actual = hashlib.sha256(
        path.read_bytes()
    ).hexdigest().upper()

    if actual != EXPECTED_SHA256:
        raise RuntimeError(
            "EXP-039 runtime contract SHA-256 mismatch."
        )

    if _cached_module is None:
        spec = importlib.util.spec_from_file_location(
            "exp039_stable_runtime_abort_v2",
            path,
        )

        if spec is None or spec.loader is None:
            raise RuntimeError(
                "Cannot load EXP-039 runtime contract."
            )

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _cached_module = module

    return _cached_module
