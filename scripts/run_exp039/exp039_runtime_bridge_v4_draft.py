"""
EXP-039 isolated runtime bridge ? DRAFT ONLY.

Frozen EXP-037 provides runtime utilities and constants.
EXP-039 supplies the adaptation implementation and sequence logic.

Importing this module does not start an experiment.
Public execution entrypoints remain disabled.
"""

from pathlib import Path
import hashlib
import importlib.util


ROOT = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parent

DEPENDENCIES = {
    "exp037": (
        ROOT / "scripts/run_exp037/run_exp037.py",
        "83AF5E275F4E922ADE7AA77B88FD3CED5BA20AF53255E5F07DEC202AED905BF5",
    ),
    "runner": (
        FOLDER / "exp039_integrated_runner_v5_draft.py",
        "4A423A737AE58177DDDAA0E3E9C4D6BC6113B4B7D1EE269B5A495E4A2398D66F",
    ),
    "adaptation": (
        FOLDER / "adaptation_function_draft.py",
        "81DC1E8A04E00ED0DF75B249FF252FDB7028D34C6CC5BC496A83A88652943BB9",
    ),
}


def verify_dependencies():
    for name, (path, expected) in DEPENDENCIES.items():
        actual = hashlib.sha256(
            path.read_bytes()
        ).hexdigest().upper()

        if actual != expected:
            raise RuntimeError(
                f"EXP-039 runtime integrity failure: {name}"
            )

    return True


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise ImportError(str(path))

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def build_sequence_namespace():
    """
    Assemble dependencies without invoking sequence processing.

    This is an integration interface, not execution authorization.
    """
    verify_dependencies()

    exp037 = load_module(
        DEPENDENCIES["exp037"][0],
        "_exp039_frozen_exp037_runtime",
    )

    adaptation = load_module(
        DEPENDENCIES["adaptation"][0],
        "_exp039_adaptation_runtime",
    )

    # The copied runner has annotations requiring Path at import time.
    # Supply its runtime namespace before executing the module.
    runner_path = DEPENDENCIES["runner"][0]

    spec = importlib.util.spec_from_file_location(
        "_exp039_sequence_runtime",
        runner_path,
    )

    if spec is None or spec.loader is None:
        raise ImportError(str(runner_path))

    runner = importlib.util.module_from_spec(spec)

    runner.__dict__["Path"] = Path

    spec.loader.exec_module(runner)

    required = (
        "ADAM_LR",
        "EMA_ALPHA",
        "EXPECTED_TRAINABLE_PARAMS",
        "IMAGE_ROOT",
        "PRIMARY_CLASS_IDS",
        "PerClassByteTrack",
        "TAU_R",
        "TOPK_R",
        "TOPK_T",
        "append_track_outputs",
        "evaluate_sequence_predictions",
        "exp035",
        "filter_degenerate_postclip_predictions",
        "initialize_adaptation_state",
        "new_track_lists",
        "parse_sequence_xml",
        "predict_primary_frame_with_provenance",
        "synchronize_cuda",
        "verify_unfused_structure",
    )

    for name in required:
        runner.__dict__[name] = getattr(exp037, name)

    # EXP-039 must never identify itself as EXP-037.
    runner.__dict__["EXPERIMENT_ID"] = (
        "EXP-039_YOLO11s_UADETRAC_Train_"
        "ReliabilityIndependentMatchedSchedule"
    )


    # Resolve the adaptation function's EXP-037 global dependencies.
    # This changes runtime wiring only, not the frozen algorithms.
    adaptation_dependencies = (
        "EMA_ALPHA",
        "ENTROPY_EPS",
        "EVEN_FACTOR",
        "EXPECTED_TRAINABLE_PARAMS",
        "EXPECTED_TRAINABLE_TENSORS",
        "F",
        "LOSS_EPS",
        "ODD_FACTOR",
        "TOPK_T",
        "TRAINABLE_PREFIX",
        "bernoulli_js_from_student_logits",
        "build_observation_memory",
        "compute_frozen_reliability",
        "math",
        "preprocess_bgr_unfused",
        "teacher_raw_scores",
        "torch",
    )

    for name in adaptation_dependencies:
        adaptation.__dict__[name] = getattr(exp037, name)

    runner.__dict__["adapt_current_frame"] = (
        adaptation.adapt_current_frame
    )

    # The copied sequence also uses these runtime imports.
    for name in ("np", "torch", "time"):
        runner.__dict__[name] = getattr(exp037, name)

    runner.__dict__["Path"] = Path

    return runner


def run_sequence_exp039(*args, **kwargs):
    raise NotImplementedError(
        "EXP-039 execution remains disabled."
    )


def run_full_exp039(*args, **kwargs):
    raise NotImplementedError(
        "EXP-039 execution remains disabled."
    )
