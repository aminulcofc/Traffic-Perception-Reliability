"""
EXP-039 seed-42 batch controller preparation.

VALIDATION ONLY. No GPU execution or output publication.
"""
from pathlib import Path
import hashlib
import importlib.util
import json

HERE = Path(__file__).resolve().parent

DEPENDENCIES = {
    "validation": (
        "exp039_batch_seed42_validation_draft.py",
        "663488447109F38D09ACD487289832EC2AB9684E9EAB0E6736F577C8443CBCDA",
    ),
    "bridge": (
        "exp039_runtime_bridge_v4_draft.py",
        "D6F1BF82852746661A6C9F69BDAD8125CB666881C41EC0BCD8F1B1971770E637",
    ),
    "orchestrator": (
        "exp039_transactional_orchestrator_v6_draft.py",
        "C7D0E4460D3A4B1EFDF175C093D972404C8EB1BF6D9E260F6B92DADAD7897551",
    ),
    "runner": (
        "exp039_integrated_runner_v5_draft.py",
        "4A423A737AE58177DDDAA0E3E9C4D6BC6113B4B7D1EE269B5A495E4A2398D66F",
    ),
    "adaptation": (
        "adaptation_function_draft.py",
        "81DC1E8A04E00ED0DF75B249FF252FDB7028D34C6CC5BC496A83A88652943BB9",
    ),
    "accounting": (
        "exp039_sequence_accounting_draft.py",
        "D1C9C2F5948D5C52BD5E42E52E9EF8DF657623BB2AB69455D6EA7B9A02E2E97B",
    ),
    "frame_accounting": (
        "exp039_independent_frame_accounting_draft.py",
        "EFF045D64CE0DE3C67BAC45675A6EC0C15C1DFF72AA02BE28906A56DF8FCE9E8",
    ),
    "publication": (
        "exp039_safe_publication_v2_draft.py",
        "3980DFE308D2D5743968EFE63D2D6DEA0C35850C2B8CCADD12ABC58415449985",
    ),
}

def verify_dependencies():
    for name, (filename, expected) in DEPENDENCIES.items():
        path = HERE / filename
        actual = hashlib.sha256(path.read_bytes()).hexdigest().upper()
        if actual != expected:
            raise RuntimeError(f"Dependency mismatch: {name}: {filename}")

def load_validation():
    path = HERE / DEPENDENCIES["validation"][0]
    spec = importlib.util.spec_from_file_location(
        "_exp039_batch_validation", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(path.name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def prepare_manifest():
    verify_dependencies()
    validation = load_validation()
    validation.validate()

    schedule = json.loads(validation.SCHEDULE.read_text(encoding="utf-8-sig"))
    entries = schedule["sequences"]
    pilot_name = "MVI_20032"

    if len(entries) != 60:
        raise RuntimeError("Unexpected sequence count.")

    manifest = []
    for entry in entries:
        name = entry["sequence_name"]
        if name == pilot_name:
            continue

        selected = entry["selected_frame_indices"]
        prepared = {
            "sequence_name": name,
            "seed": 42,
            "frame_count": entry["frame_count"],
            "historical_update_budget": entry["historical_update_budget"],
            "scheduled_frames": frozenset(selected),
        }

        if len(prepared["scheduled_frames"]) != prepared["historical_update_budget"]:
            raise RuntimeError(f"Invalid update budget: {name}")

        manifest.append(prepared)

    if len(manifest) != 59:
        raise RuntimeError("Expected exactly 59 remaining sequences.")

    if sum(x["frame_count"] for x in manifest) != 83354:
        raise RuntimeError("Remaining frame total mismatch.")

    if sum(x["historical_update_budget"] for x in manifest) != 50246:
        raise RuntimeError("Remaining update total mismatch.")

    zero_budget = sorted(
        x["sequence_name"] for x in manifest
        if x["historical_update_budget"] == 0
    )
    if zero_budget != ["MVI_39851", "MVI_63525"]:
        raise RuntimeError("Unexpected zero-budget sequences.")

    print("=== EXP-039 BATCH CONTROLLER PREPARATION ===")
    print("SEED=42")
    print("COMPLETED_PILOT_EXCLUDED=True")
    print("REMAINING_SEQUENCES=", len(manifest))
    print("REMAINING_FRAMES=", sum(x["frame_count"] for x in manifest))
    print("REMAINING_UPDATES=", sum(x["historical_update_budget"] for x in manifest))
    print("ZERO_BUDGET_SEQUENCES=", ",".join(zero_budget))
    print("NEXT_SEQUENCE=", manifest[0]["sequence_name"])
    print("VALIDATION_STATUS=PASS")
    print("GPU_EXECUTION=False")
    print("RESULTS_MODIFIED=False")
    return manifest

def run_sequence(*args, **kwargs):
    raise PermissionError("EXP-039 batch execution is not authorized.")

def run_batch(*args, **kwargs):
    raise PermissionError("EXP-039 batch execution is not authorized.")

if __name__ == "__main__":
    prepare_manifest()
