import dataclasses
"""EXP-039 isolated transactional orchestration DRAFT.

Internal function only. Public experiment execution remains disabled.
A failed sequence is discarded; in-place resumption is prohibited.
"""

from pathlib import Path
import hashlib
import importlib.util
import json
import math

HERE = Path(__file__).resolve().parent

DEPENDENCIES = {
    "exp039_runtime_bridge_v4_draft.py":
        "D6F1BF82852746661A6C9F69BDAD8125CB666881C41EC0BCD8F1B1971770E637",
    "exp039_sequence_accounting_draft.py":
        "D1C9C2F5948D5C52BD5E42E52E9EF8DF657623BB2AB69455D6EA7B9A02E2E97B",
    "exp039_safe_publication_v2_draft.py":
        "3980DFE308D2D5743968EFE63D2D6DEA0C35850C2B8CCADD12ABC58415449985",
    "exp039_independent_frame_accounting_draft.py": "EFF045D64CE0DE3C67BAC45675A6EC0C15C1DFF72AA02BE28906A56DF8FCE9E8",
}

def load_verified(filename):
    path = HERE / filename
    digest = hashlib.sha256(path.read_bytes()).hexdigest().upper()
    if digest != DEPENDENCIES[filename]:
        raise RuntimeError("Dependency integrity failure: " + filename)

    spec = importlib.util.spec_from_file_location(
        "_exp039_orchestration_" + filename.replace(".", "_"),
        path,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def json_compatible(value):
    """Strict conversion of supported numeric and array values."""
    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite result cannot be published.")
        return value

    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return json_compatible(dataclasses.asdict(value))

    if isinstance(value, dict):
        return {
            str(key): json_compatible(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]

    if hasattr(value, "tolist"):
        return json_compatible(value.tolist())

    if hasattr(value, "item"):
        return json_compatible(value.item())

    raise TypeError(
        "Unsupported publication value: " + type(value).__name__
    )

def write_json_exclusive(path, payload):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(
            json_compatible(payload),
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        stream.write("\n")
        stream.flush()
        import os
        os.fsync(stream.fileno())

def actual_counters(summary, prepared):
    adaptation = summary["adaptation"]
    n = summary["chronological_image_frames"]
    k = adaptation["scheduled_update_budget"]

    if n != prepared["frame_count"]:
        raise RuntimeError("Actual chronological frame mismatch.")

    if k != prepared["historical_update_budget"]:
        raise RuntimeError("Actual scheduled budget mismatch.")

    if adaptation["schedule_seed"] != prepared["seed"]:
        raise RuntimeError("Actual schedule seed mismatch.")

    return {
        "chronological_frames": n,
        "scheduled_memberships": k,
        "optimizer_steps": adaptation["optimizer_steps"],
        "ema_updates": adaptation["ema_updates"],
        "adaptation_loss_count": adaptation["adaptation_loss_count"],
        "reliability_evaluated_frames":
            adaptation["reliability_evaluated_frames"],
        "reliability_accepted_frames": adaptation["accepted_frames"],
        "reliability_rejected_frames": adaptation["rejected_frames"],
        "temporal_memory_refresh_frames":
            adaptation["temporal_memory_refresh_frames"],
        "temporal_active_updates":
            adaptation["temporal_active_updates"],
        "temporal_loss_count": adaptation["temporal_loss_count"],
    }

def execute_prepared_sequence_internal(
    *,
    xml_path,
    prepared,
    stage,
    final_directory,
):
    """Internal draft: caller must separately authorize real execution."""
    bridge = load_verified("exp039_runtime_bridge_v4_draft.py")
    accounting = load_verified("exp039_sequence_accounting_draft.py")
    publication = load_verified("exp039_safe_publication_v2_draft.py")

    stage = Path(stage).resolve()
    final_directory = Path(final_directory).resolve()

    if (
        stage.parent.name != "_staging"
        or final_directory.parent != stage.parent.parent
        or stage == final_directory
    ):
        raise ValueError("Invalid transactional directory layout.")

    if stage.exists() or final_directory.exists():
        raise FileExistsError(
            "Existing stage/final path; refusing overwrite or resume."
        )

    if not stage.parent.is_dir():
        raise FileNotFoundError(
            "Pre-existing _staging parent required."
        )

    stage.mkdir(parents=False, exist_ok=False)

    try:
        runner = bridge.build_sequence_namespace()

        observer_module = load_verified(
            "exp039_independent_frame_accounting_draft.py"
        )
        observer = observer_module.new_observer(prepared)
        original_adaptation = runner.adapt_current_frame

        def observed_adaptation(**kwargs):
            return observer_module.observe_call(
                observer, original_adaptation, **kwargs
            )

        runner.adapt_current_frame = observed_adaptation
        try:
            detection, tracking, summary, tracking_metrics = (
                runner._exp039_sequence_integration_reference(
                    Path(xml_path), prepared
                )
            )
        finally:
            runner.adapt_current_frame = original_adaptation

        counters = observer_module.compare_runner_summary(
            observer, summary
        )
        if counters != actual_counters(summary, prepared):
            raise RuntimeError(
                "Independent and reported counters disagree."
            )
        result = accounting.validate_sequence_accounting(
            prepared,
            counters,
        )

        if result.get("accounting_valid") is not True:
            raise RuntimeError("Sequence accounting rejected.")

        artifacts = {
            "detection.json": detection,
            "tracking.json": tracking,
            "summary.json": summary,
            "tracking_metrics.json": tracking_metrics,
            "accounting.json": result,
        }

        for filename, payload in artifacts.items():
            write_json_exclusive(stage / filename, payload)

        completion = {
            "completion_status": "COMPLETE",
            "evaluation_eligible": True,
            "accounting_valid": True,
            "sequence_name": prepared["sequence_name"],
            "seed": prepared["seed"],
            "frame_count": prepared["frame_count"],
            "scheduled_update_budget":
                prepared["historical_update_budget"],
        }

        required = tuple(artifacts)

        return publication.publish_verified_sequence(
            stage=stage,
            final_directory=final_directory,
            completion_record=completion,
            required_artifacts=required,
        )

    except BaseException:
        if stage.exists():
            publication.discard_unpublished_stage(stage)
        raise

def run_sequence_exp039(*args, **kwargs):
    raise NotImplementedError(
        "EXP-039 real execution requires explicit authorization."
    )

def run_full_exp039(*args, **kwargs):
    raise NotImplementedError(
        "EXP-039 full execution remains disabled."
    )
