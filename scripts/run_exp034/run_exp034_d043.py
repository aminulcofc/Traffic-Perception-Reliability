from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from src.ua_detrac.annotations import parse_sequence_xml
from src.ua_detrac.evaluator import (
    aggregate_sequence_results,
    evaluate_sequence_predictions,
)
from src.ua_detrac.inference import (
    predict_primary_frame,
    verify_inference_provenance,
    verify_source_model_taxonomy,
)
from src.ua_detrac.metrics import summarize_ap
from src.ua_detrac.provenance import evaluator_provenance

from scripts.run_exp034.d043_policy import (
    D043_PROTOCOL_SHA256,
    filter_degenerate_postclip_predictions,
)


EXPERIMENT_ID = "EXP-034_YOLO11s_UADETRAC_Train_SourceOnly_Sequential"
RUNNER_VARIANT = "D043"

REPO_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = (
    REPO_ROOT
    / "experiments"
    / "EXP-001_YOLO11s_D0_ClearDay_Train"
    / "weights"
    / "best.pt"
)

DATA_ROOT = Path(
    r"C:\Users\aminu\traffic-ctta-data\UA-DETRAC\working"
)

XML_ROOT = (
    DATA_ROOT
    / "DETRAC-Annos"
    / "Train-XML"
    / "DETRAC-Train-Annotations-XML"
)

IMAGE_ROOT = DATA_ROOT / "DETRAC-Images"

OUTPUT_ROOT = (
    REPO_ROOT
    / "experiments"
    / "milestone_3A_ctta"
    / "development"
    / EXPERIMENT_ID
)

SEQUENCE_ROOT = OUTPUT_ROOT / "sequence_results"

PROTOCOL_PATH = (
    REPO_ROOT
    / "docs"
    / "project_management"
    / "UA-DETRAC-D042.md"
)

D043_PROTOCOL_PATH = (
    REPO_ROOT
    / "docs"
    / "project_management"
    / "UA-DETRAC-D043-DEGENERATE-PREDICTION-POLICY.md"
)

D043_POLICY_MODULE_PATH = (
    REPO_ROOT
    / "scripts"
    / "run_exp034"
    / "d043_policy.py"
)

DECISION_LOG_PATH = (
    REPO_ROOT
    / "docs"
    / "project_management"
    / "DECISION_LOG.md"
)

EXPECTED_PROTOCOL_SHA256 = (
    "F54462D6DFF55E356958FDEA224F3CDBA9775CFCB6197179B965D3E32450D080"
)

EXPECTED_D043_PROTOCOL_SHA256 = (
    "C749856FF072FAF93D75E6CAAAF7ED29095F7BCF09B88A4635FF18207295E78E"
)

EXPECTED_D043_POLICY_MODULE_SHA256 = (
    "1619B107F2971CCDF6C86C20B7E75B18AE874E4295060EDCFA79CBB7D010DD1F"
)

EXPECTED_DECISION_LOG_SHA256 = (
    "84A8D35954A847AD8A94ECFB6E3F8FB1E6BF2C094F46CB7888AE62D2B58F58CF"
)

EXPECTED_CHECKPOINT_SHA256 = (
    "D870EB51EFB7815FE73F4169924134CCE5AF12BD5714F605AF519C01DD28BA4A"
)

EXPECTED_MODULE_SHA256 = {
    "geometry.py":
        "95CB1572BF4C0E6E8F957CF38E3A2D250501BE1671A80ED5AF63B3A8C0E95F33",
    "annotations.py":
        "34736F226F3187B5B8B8045A51BA87AFECEFFCD75E71476A1CAF234AB3B8351E",
    "metrics.py":
        "2844BA86E0878E4C4A9A5511FD28724F3E5264AB5BC6F13F2288E155CA0F062B",
    "evaluator.py":
        "F5D6EA335E0E6AD2656736484B1307A9DB6B56513B42CE1BCB09D1407AC6C57F",
    "taxonomy.py":
        "F0642659A3970B547716214E2642A88158356141E7F9C3A14C8B39DE4C6984EC",
    "inference.py":
        "9235899025EBABE2BCAC326D67FE4FFD3638B3295257CE0902930BD5C432BBBD",
    "provenance.py":
        "2F9121380254C303FBF5DE9EEF8EC925E8DD18F187B557128EEAFD7E38BBF017",
}

EXPECTED_TRAIN_SEQUENCE_COUNT = 60
EXPECTED_TRAIN_IMAGE_FRAMES = 83791
EXPECTED_XML_PRESENT_FRAMES = 82085
EXPECTED_PRIMARY_GT = 537504
EXPECTED_VALID_IGNORED_REGIONS = 244
EXPECTED_INVALID_IGNORED_REGIONS = 0

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

D043_PROVABLY_REUSABLE_PRE_D043_SEQUENCES = {
    "MVI_20011",
    "MVI_20012",
    "MVI_20032",
    "MVI_20033",
    "MVI_20034",
    "MVI_20035",
    "MVI_20051",
    "MVI_20052",
    "MVI_20061",
    "MVI_20062",
    "MVI_20063",
    "MVI_20064",
    "MVI_20065",
    "MVI_39771",
    "MVI_39801",
    "MVI_39821",
    "MVI_39861",
    "MVI_40131",
    "MVI_40141",
    "MVI_40161",
    "MVI_40171",
    "MVI_40172",
    "MVI_40181",
    "MVI_40191",
}

D043_REPROCESS_REQUIRED_SEQUENCES = {
    "MVI_39761",
    "MVI_39781",
    "MVI_39811",
    "MVI_39851",
    "MVI_39931",
    "MVI_40152",
    "MVI_40162",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def json_dump(path: Path, obj) -> None:
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def frame_number(path: Path) -> int:
    match = re.fullmatch(r"img(\d+)", path.stem, flags=re.IGNORECASE)
    if match is None:
        raise RuntimeError(f"Unexpected UA-DETRAC frame filename: {path.name}")
    return int(match.group(1))


def ordered_images(sequence_dir: Path) -> list[Path]:
    images = [
        p for p in sequence_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    images.sort(key=frame_number)

    numbers = [frame_number(p) for p in images]
    expected = list(range(1, len(images) + 1))

    if numbers != expected:
        raise RuntimeError(
            f"Non-contiguous chronological frames in {sequence_dir.name}"
        )

    return images


def verify_module_hashes() -> dict[str, str]:
    module_root = REPO_ROOT / "src" / "ua_detrac"
    observed = {}

    for filename, expected in EXPECTED_MODULE_SHA256.items():
        path = module_root / filename

        if not path.is_file():
            raise FileNotFoundError(path)

        actual = sha256_file(path)
        observed[filename] = actual

        if actual != expected:
            raise RuntimeError(
                f"Frozen module hash mismatch for {filename}: "
                f"expected {expected}, got {actual}"
            )

    return observed


def verify_governance() -> dict:
    if not PROTOCOL_PATH.is_file():
        raise FileNotFoundError(PROTOCOL_PATH)

    if not D043_PROTOCOL_PATH.is_file():
        raise FileNotFoundError(D043_PROTOCOL_PATH)

    if not D043_POLICY_MODULE_PATH.is_file():
        raise FileNotFoundError(D043_POLICY_MODULE_PATH)

    if not DECISION_LOG_PATH.is_file():
        raise FileNotFoundError(DECISION_LOG_PATH)

    protocol_sha = sha256_file(PROTOCOL_PATH)
    d043_protocol_sha = sha256_file(D043_PROTOCOL_PATH)
    d043_policy_module_sha = sha256_file(D043_POLICY_MODULE_PATH)
    decision_sha = sha256_file(DECISION_LOG_PATH)

    if protocol_sha != EXPECTED_PROTOCOL_SHA256:
        raise RuntimeError(
            "D042 protocol hash mismatch: "
            f"expected {EXPECTED_PROTOCOL_SHA256}, got {protocol_sha}"
        )

    if d043_protocol_sha != EXPECTED_D043_PROTOCOL_SHA256:
        raise RuntimeError(
            "D043 protocol hash mismatch: "
            f"expected {EXPECTED_D043_PROTOCOL_SHA256}, "
            f"got {d043_protocol_sha}"
        )

    if D043_PROTOCOL_SHA256 != EXPECTED_D043_PROTOCOL_SHA256:
        raise RuntimeError(
            "Imported D043 policy protocol binding mismatch."
        )

    if d043_policy_module_sha != EXPECTED_D043_POLICY_MODULE_SHA256:
        raise RuntimeError(
            "D043 policy-module hash mismatch: "
            f"expected {EXPECTED_D043_POLICY_MODULE_SHA256}, "
            f"got {d043_policy_module_sha}"
        )

    if decision_sha != EXPECTED_DECISION_LOG_SHA256:
        raise RuntimeError(
            "Post-D043 DECISION_LOG hash mismatch: "
            f"expected {EXPECTED_DECISION_LOG_SHA256}, got {decision_sha}"
        )

    return {
        "d042_protocol_path": str(PROTOCOL_PATH),
        "d042_protocol_sha256": protocol_sha,
        "d043_protocol_path": str(D043_PROTOCOL_PATH),
        "d043_protocol_sha256": d043_protocol_sha,
        "d043_policy_module_path": str(D043_POLICY_MODULE_PATH),
        "d043_policy_module_sha256": d043_policy_module_sha,
        "decision_log_path": str(DECISION_LOG_PATH),
        "decision_log_sha256": decision_sha,
    }


def audit_train_layout() -> tuple[list[Path], dict]:
    if not XML_ROOT.is_dir():
        raise FileNotFoundError(XML_ROOT)

    if not IMAGE_ROOT.is_dir():
        raise FileNotFoundError(IMAGE_ROOT)

    xml_files = sorted(XML_ROOT.glob("*.xml"))

    if len(xml_files) != EXPECTED_TRAIN_SEQUENCE_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_TRAIN_SEQUENCE_COUNT} Train XML files, "
            f"found {len(xml_files)}"
        )

    sequence_names = [p.stem for p in xml_files]

    if len(sequence_names) != len(set(sequence_names)):
        raise RuntimeError("Duplicate UA-DETRAC Train sequence names.")

    total_images = 0
    total_xml_present = 0
    total_primary_gt = 0
    total_valid_ignored = 0
    total_invalid_ignored = 0
    sequence_layout = []

    for xml_path in xml_files:
        sequence_name = xml_path.stem
        sequence_dir = IMAGE_ROOT / sequence_name

        if not sequence_dir.is_dir():
            raise FileNotFoundError(sequence_dir)

        images = ordered_images(sequence_dir)
        image_numbers = {frame_number(p) for p in images}

        annotations = parse_sequence_xml(xml_path)

        if annotations.sequence_name != sequence_name:
            raise RuntimeError(
                f"XML sequence-name mismatch: filename={sequence_name}, "
                f"XML={annotations.sequence_name}"
            )

        xml_frames = set(annotations.xml_present_frames)

        if not xml_frames.issubset(image_numbers):
            missing = sorted(xml_frames - image_numbers)
            raise RuntimeError(
                f"{sequence_name}: XML-present frames missing images: "
                f"{missing[:10]}"
            )

        total_images += len(images)
        total_xml_present += len(annotations.xml_present_frames)
        total_primary_gt += len(annotations.primary_ground_truth)
        total_valid_ignored += len(annotations.ignored_regions)
        total_invalid_ignored += len(annotations.invalid_ignored_regions)

        sequence_layout.append({
            "sequence_name": sequence_name,
            "image_frames": len(images),
            "xml_present_frames": len(annotations.xml_present_frames),
            "xml_omitted_frames": (
                len(images) - len(annotations.xml_present_frames)
            ),
            "primary_gt_count": len(annotations.primary_ground_truth),
            "valid_ignored_regions": len(annotations.ignored_regions),
            "invalid_ignored_regions": len(
                annotations.invalid_ignored_regions
            ),
        })

    observed = {
        "sequence_count": len(xml_files),
        "total_image_frames": total_images,
        "xml_present_frames": total_xml_present,
        "xml_omitted_frames": total_images - total_xml_present,
        "primary_gt_count": total_primary_gt,
        "valid_ignored_regions": total_valid_ignored,
        "invalid_ignored_regions": total_invalid_ignored,
        "sequences": sequence_layout,
    }

    exact_checks = {
        "sequence_count":
            (observed["sequence_count"], EXPECTED_TRAIN_SEQUENCE_COUNT),
        "total_image_frames":
            (observed["total_image_frames"], EXPECTED_TRAIN_IMAGE_FRAMES),
        "xml_present_frames":
            (observed["xml_present_frames"], EXPECTED_XML_PRESENT_FRAMES),
        "primary_gt_count":
            (observed["primary_gt_count"], EXPECTED_PRIMARY_GT),
        "valid_ignored_regions":
            (
                observed["valid_ignored_regions"],
                EXPECTED_VALID_IGNORED_REGIONS,
            ),
        "invalid_ignored_regions":
            (
                observed["invalid_ignored_regions"],
                EXPECTED_INVALID_IGNORED_REGIONS,
            ),
    }

    for name, (actual, expected) in exact_checks.items():
        if actual != expected:
            raise RuntimeError(
                f"Train-layout frozen-count mismatch for {name}: "
                f"expected {expected}, got {actual}"
            )

    return xml_files, observed


def audit_existing_artifact_compatibility() -> dict:
    if not SEQUENCE_ROOT.exists():
        return {
            "complete_artifact_pairs": 0,
            "d043_complete": [],
            "provably_reusable_pre_d043": [],
            "reprocess_required_present": [],
            "unexpected": [],
            "partial_json_only": [],
            "partial_npz_only": [],
        }

    json_files = sorted(SEQUENCE_ROOT.glob("MVI_*.json"))
    npz_files = sorted(SEQUENCE_ROOT.glob("MVI_*.npz"))

    json_names = {p.stem for p in json_files}
    npz_names = {p.stem for p in npz_files}

    json_only = sorted(json_names - npz_names)
    npz_only = sorted(npz_names - json_names)

    if json_only or npz_only:
        raise RuntimeError(
            "Partial sequence artifact pair detected: "
            f"json_only={json_only}, npz_only={npz_only}"
        )

    d043_complete = []
    reusable = []
    reprocess_required = []
    unexpected = []

    for sequence_name in sorted(json_names & npz_names):
        summary_path = SEQUENCE_ROOT / f"{sequence_name}.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        if (
            summary.get("d043_protocol_sha256")
            == EXPECTED_D043_PROTOCOL_SHA256
            and summary.get("d043_policy_module_sha256")
            == EXPECTED_D043_POLICY_MODULE_SHA256
        ):
            d043_complete.append(sequence_name)
            continue

        if sequence_name in D043_PROVABLY_REUSABLE_PRE_D043_SEQUENCES:
            if int(summary["xml_omitted_frames_processed"]) != 0:
                raise RuntimeError(
                    f"Frozen reusable sequence unexpectedly has omitted "
                    f"frames: {sequence_name}"
                )
            reusable.append(sequence_name)
            continue

        if sequence_name in D043_REPROCESS_REQUIRED_SEQUENCES:
            reprocess_required.append(sequence_name)
            continue

        unexpected.append(sequence_name)

    return {
        "complete_artifact_pairs": len(json_names & npz_names),
        "d043_complete": d043_complete,
        "provably_reusable_pre_d043": reusable,
        "reprocess_required_present": reprocess_required,
        "unexpected": unexpected,
        "partial_json_only": json_only,
        "partial_npz_only": npz_only,
    }


def hardware_metadata() -> dict:
    cuda_available = torch.cuda.is_available()

    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "torch_cuda_version": torch.version.cuda,
        "gpu_name": (
            torch.cuda.get_device_name(0) if cuda_available else None
        ),
    }


def save_sequence_result(
    sequence_name: str,
    result: dict,
    summary: dict,
) -> None:
    SEQUENCE_ROOT.mkdir(parents=True, exist_ok=True)

    npz_path = SEQUENCE_ROOT / f"{sequence_name}.npz"
    json_path = SEQUENCE_ROOT / f"{sequence_name}.json"

    np.savez_compressed(
        npz_path,
        correct=np.asarray(result["correct"], dtype=bool),
        confidences=np.asarray(
            result["confidences"], dtype=np.float32
        ),
        pred_classes=np.asarray(
            result["pred_classes"], dtype=np.float32
        ),
        target_classes=np.asarray(
            result["target_classes"], dtype=np.float32
        ),
    )

    json_dump(json_path, summary)


def load_sequence_result(sequence_name: str) -> tuple[dict, dict]:
    npz_path = SEQUENCE_ROOT / f"{sequence_name}.npz"
    json_path = SEQUENCE_ROOT / f"{sequence_name}.json"

    if not npz_path.is_file() or not json_path.is_file():
        raise RuntimeError(
            f"Incomplete resume artifact for {sequence_name}"
        )

    summary = json.loads(json_path.read_text(encoding="utf-8"))

    if summary.get("experiment_id") != EXPERIMENT_ID:
        raise RuntimeError(
            f"Resume experiment-ID mismatch for {sequence_name}"
        )

    if summary.get("protocol_sha256") != EXPECTED_PROTOCOL_SHA256:
        raise RuntimeError(
            f"D042 protocol mismatch for {sequence_name}"
        )

    is_d043 = (
        summary.get("d043_protocol_sha256")
        == EXPECTED_D043_PROTOCOL_SHA256
        and summary.get("d043_policy_module_sha256")
        == EXPECTED_D043_POLICY_MODULE_SHA256
    )

    is_provably_reusable_pre_d043 = (
        sequence_name in D043_PROVABLY_REUSABLE_PRE_D043_SEQUENCES
        and int(summary["xml_omitted_frames_processed"]) == 0
        and "d043_protocol_sha256" not in summary
    )

    if sequence_name in D043_REPROCESS_REQUIRED_SEQUENCES and not is_d043:
        raise RuntimeError(
            f"{sequence_name} is frozen by D043 as reprocess-required. "
            "Its pre-D043 artifact must not be reused."
        )

    if not is_d043 and not is_provably_reusable_pre_d043:
        raise RuntimeError(
            f"Artifact for {sequence_name} is not authorized for D043 reuse."
        )

    if is_provably_reusable_pre_d043:
        raw_primary = int(
            summary["primary_prediction_count_all_frames"]
        )

        summary = dict(summary)
        summary["d043_protocol_sha256"] = EXPECTED_D043_PROTOCOL_SHA256
        summary["d043_policy_module_sha256"] = (
            EXPECTED_D043_POLICY_MODULE_SHA256
        )
        summary["d043_accounting_origin"] = (
            "DERIVED_FROM_PROVABLY_COMPATIBLE_PRE_D043_ARTIFACT"
        )
        summary["raw_primary_prediction_count_all_frames"] = raw_primary
        summary["degenerate_postclip_count_all_frames"] = 0
        summary["positive_area_prediction_count_all_frames"] = raw_primary

    arrays = np.load(npz_path, allow_pickle=False)

    result = {
        "sequence_name": sequence_name,
        "evaluated_frames": int(summary["evaluated_frames"]),
        "frames_with_predictions": int(
            summary["frames_with_predictions"]
        ),
        "primary_gt_count": int(summary["primary_gt_count"]),
        "retained_predictions": int(summary["retained_predictions"]),
        "suppressed_predictions": int(
            summary["suppressed_predictions"]
        ),
        "correct": arrays["correct"],
        "confidences": arrays["confidences"],
        "pred_classes": arrays["pred_classes"],
        "target_classes": arrays["target_classes"],
    }

    return result, summary


def sequence_optional_metrics(result: dict):
    target_ids = set(
        np.asarray(result["target_classes"], dtype=int).tolist()
    )

    if target_ids != {0, 1}:
        return None

    return summarize_ap(
        result["correct"],
        result["confidences"],
        result["pred_classes"],
        result["target_classes"],
    )


def synchronize_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_sequence(xml_path: Path) -> tuple[dict, dict]:
    from ultralytics import YOLO

    sequence_name = xml_path.stem
    sequence_dir = IMAGE_ROOT / sequence_name
    images = ordered_images(sequence_dir)

    annotations = parse_sequence_xml(xml_path)

    eligible_frames = set(annotations.xml_present_frames)

    print()
    print("=" * 80)
    print("SEQUENCE:", sequence_name)
    print("IMAGE_FRAMES:", len(images))
    print("XML_PRESENT_FRAMES:", len(eligible_frames))
    print("MODEL_RESET: loading frozen EXP-001 checkpoint")
    print("=" * 80)

    load_start = time.perf_counter()
    model = YOLO(str(CHECKPOINT))
    taxonomy = verify_source_model_taxonomy(model)
    model_load_seconds = time.perf_counter() - load_start

    predictions_by_frame = {}

    raw_prediction_count = 0
    raw_primary_prediction_count = 0
    degenerate_postclip_count = 0
    positive_area_prediction_count = 0
    inference_seconds = 0.0

    for index, image_path in enumerate(images, start=1):
        frame_num = frame_number(image_path)

        synchronize_cuda()
        start = time.perf_counter()

        prediction = predict_primary_frame(model, image_path)

        synchronize_cuda()
        inference_seconds += time.perf_counter() - start

        raw_prediction_count += int(
            prediction["source_prediction_count"]
        )

        filtered = filter_degenerate_postclip_predictions(
            prediction["boxes"],
            prediction["confidences"],
            prediction["classes"],
        )

        if (
            filtered.raw_primary_prediction_count
            != int(prediction["primary_prediction_count"])
        ):
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: D043 raw-primary "
                "accounting mismatch."
            )

        raw_primary_prediction_count += (
            filtered.raw_primary_prediction_count
        )
        degenerate_postclip_count += (
            filtered.degenerate_postclip_count
        )
        positive_area_prediction_count += (
            filtered.positive_area_prediction_count
        )

        # Every chronological frame receives D043 geometry validation.
        # Only XML-present frames are routed into the frozen D042 evaluator.
        if frame_num in eligible_frames:
            predictions_by_frame[frame_num] = {
                "boxes": filtered.boxes,
                "confidences": filtered.confidences,
                "classes": filtered.classes,
            }

        if index == 1 or index % 100 == 0 or index == len(images):
            print(
                f"{sequence_name}: "
                f"{index}/{len(images)} chronological frames"
            )

    result = evaluate_sequence_predictions(
        annotations,
        predictions_by_frame,
    )

    if result["evaluated_frames"] != len(eligible_frames):
        raise RuntimeError(
            f"{sequence_name}: evaluator frame-count mismatch"
        )

    optional_metrics = sequence_optional_metrics(result)

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "sequence_name": sequence_name,
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "d043_protocol_sha256": EXPECTED_D043_PROTOCOL_SHA256,
        "d043_policy_module_sha256":
            EXPECTED_D043_POLICY_MODULE_SHA256,
        "d043_accounting_origin": "DIRECT_D043_EXECUTION",
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "source_taxonomy": {
            str(k): v for k, v in taxonomy.items()
        },
        "chronological_image_frames": len(images),
        "xml_present_frames": len(eligible_frames),
        "xml_omitted_frames_processed": (
            len(images) - len(eligible_frames)
        ),
        "evaluated_frames": int(result["evaluated_frames"]),
        "frames_with_predictions": int(
            result["frames_with_predictions"]
        ),
        "primary_gt_count": int(result["primary_gt_count"]),
        "retained_predictions": int(
            result["retained_predictions"]
        ),
        "suppressed_predictions": int(
            result["suppressed_predictions"]
        ),
        "source_prediction_count_all_frames":
            raw_prediction_count,
        "primary_prediction_count_all_frames":
            raw_primary_prediction_count,
        "raw_primary_prediction_count_all_frames":
            raw_primary_prediction_count,
        "degenerate_postclip_count_all_frames":
            degenerate_postclip_count,
        "positive_area_prediction_count_all_frames":
            positive_area_prediction_count,
        "model_load_seconds": model_load_seconds,
        "inference_seconds_all_chronological_frames":
            inference_seconds,
        "inference_fps_all_chronological_frames": (
            len(images) / inference_seconds
            if inference_seconds > 0 else None
        ),
        "sequence_ap_summary_if_both_primary_classes_present":
            optional_metrics,
    }

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result, summary


def write_sequence_csv(sequence_summaries: list[dict]) -> None:
    path = OUTPUT_ROOT / "sequence_summary.csv"

    fields = [
        "sequence_name",
        "chronological_image_frames",
        "xml_present_frames",
        "xml_omitted_frames_processed",
        "evaluated_frames",
        "frames_with_predictions",
        "primary_gt_count",
        "retained_predictions",
        "suppressed_predictions",
        "source_prediction_count_all_frames",
        "primary_prediction_count_all_frames",
        "raw_primary_prediction_count_all_frames",
        "degenerate_postclip_count_all_frames",
        "positive_area_prediction_count_all_frames",
        "d043_accounting_origin",
        "model_load_seconds",
        "inference_seconds_all_chronological_frames",
        "inference_fps_all_chronological_frames",
    ]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()

        for row in sequence_summaries:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate frozen inputs/protocol only; do not run inference.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Reuse only complete sequence-boundary artifacts from the "
            "same frozen EXP-034 protocol."
        ),
    )

    args = parser.parse_args()

    print("EXPERIMENT_ID=", EXPERIMENT_ID)
    print("REPO_ROOT=", REPO_ROOT)
    print("OUTPUT_ROOT=", OUTPUT_ROOT)

    governance = verify_governance()
    module_hashes = verify_module_hashes()

    checkpoint_provenance = verify_inference_provenance(
        CHECKPOINT
    )

    if (
        checkpoint_provenance["checkpoint_sha256"]
        != EXPECTED_CHECKPOINT_SHA256
    ):
        raise RuntimeError("Unexpected checkpoint provenance.")

    evaluator_meta = evaluator_provenance()

    xml_files, layout = audit_train_layout()
    artifact_compatibility = audit_existing_artifact_compatibility()

    if artifact_compatibility["unexpected"]:
        raise RuntimeError(
            "Unexpected existing EXP-034 artifacts under D043: "
            f"{artifact_compatibility['unexpected']}"
        )

    preflight = {
        "experiment_id": EXPERIMENT_ID,
        "status": "PREFLIGHT_PASS",
        "split": "UA-DETRAC Train only",
        "held_out_test_accessed": False,
        "governance": governance,
        "checkpoint": {
            "path": str(CHECKPOINT),
            **checkpoint_provenance,
        },
        "module_sha256": module_hashes,
        "d043_policy_module_sha256":
            EXPECTED_D043_POLICY_MODULE_SHA256,
        "evaluator_provenance": evaluator_meta,
        "train_layout": layout,
        "artifact_compatibility": artifact_compatibility,
        "hardware": hardware_metadata(),
    }

    print()
    print("PREFLIGHT_SEQUENCE_COUNT=", layout["sequence_count"])
    print(
        "PREFLIGHT_CHRONOLOGICAL_FRAMES=",
        layout["total_image_frames"],
    )
    print(
        "PREFLIGHT_XML_PRESENT_FRAMES=",
        layout["xml_present_frames"],
    )
    print(
        "PREFLIGHT_XML_OMITTED_FRAMES=",
        layout["xml_omitted_frames"],
    )
    print("PREFLIGHT_PRIMARY_GT=", layout["primary_gt_count"])
    print(
        "D043_EXISTING_REUSABLE_PRE_D043=",
        len(
            artifact_compatibility[
                "provably_reusable_pre_d043"
            ]
        ),
    )
    print(
        "D043_EXISTING_REPROCESS_REQUIRED=",
        len(
            artifact_compatibility[
                "reprocess_required_present"
            ]
        ),
    )
    print(
        "D043_EXISTING_COMPLETE_D043=",
        len(artifact_compatibility["d043_complete"]),
    )
    print("HELD_OUT_TEST_ACCESSED=False")
    print("EXP034_D043_PREFLIGHT=PASS")

    if args.preflight:
        return

    if artifact_compatibility["reprocess_required_present"]:
        raise RuntimeError(
            "D043 execution blocked: pre-D043 artifacts requiring "
            "reprocessing are still present in the active sequence-results "
            "directory. They must first be preserved through the controlled "
            "D043 archival step. Present: "
            f"{artifact_compatibility['reprocess_required_present']}"
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    SEQUENCE_ROOT.mkdir(parents=True, exist_ok=True)

    metadata_path = OUTPUT_ROOT / "run_metadata_d043.json"

    if metadata_path.exists():
        existing = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        if not args.resume:
            raise RuntimeError(
                "run_metadata.json already exists. "
                "Use --resume only for an interrupted run."
            )

        if existing.get("experiment_id") != EXPERIMENT_ID:
            raise RuntimeError("Existing metadata experiment mismatch.")

        if (
            existing["governance"]["d043_protocol_sha256"]
            != EXPECTED_D043_PROTOCOL_SHA256
        ):
            raise RuntimeError("Existing metadata protocol mismatch.")

    else:
        preflight["status"] = "RUN_STARTED"
        preflight["run_started_utc"] = datetime.now(
            timezone.utc
        ).isoformat()
        json_dump(metadata_path, preflight)

    sequence_results = []
    sequence_summaries = []

    total_start = time.perf_counter()

    for sequence_index, xml_path in enumerate(
        xml_files,
        start=1,
    ):
        sequence_name = xml_path.stem

        npz_path = SEQUENCE_ROOT / f"{sequence_name}.npz"
        json_path = SEQUENCE_ROOT / f"{sequence_name}.json"

        if npz_path.exists() or json_path.exists():
            if not args.resume:
                raise RuntimeError(
                    f"Existing sequence artifact detected for "
                    f"{sequence_name}; rerun with --resume only if "
                    f"continuing the same frozen experiment."
                )

            result, summary = load_sequence_result(
                sequence_name
            )

            print(
                f"[{sequence_index}/{len(xml_files)}] "
                f"RESUME VERIFIED: {sequence_name}"
            )

        else:
            print(
                f"[{sequence_index}/{len(xml_files)}] "
                f"RUNNING: {sequence_name}"
            )

            result, summary = run_sequence(xml_path)

            save_sequence_result(
                sequence_name,
                result,
                summary,
            )

            print(
                f"[{sequence_index}/{len(xml_files)}] "
                f"SAVED: {sequence_name}"
            )

        sequence_results.append(result)
        sequence_summaries.append(summary)

    dataset = aggregate_sequence_results(sequence_results)

    metrics = summarize_ap(
        dataset["correct"],
        dataset["confidences"],
        dataset["pred_classes"],
        dataset["target_classes"],
    )

    total_wall_seconds = time.perf_counter() - total_start

    total_chronological_frames = sum(
        int(x["chronological_image_frames"])
        for x in sequence_summaries
    )

    total_inference_seconds = sum(
        float(
            x["inference_seconds_all_chronological_frames"]
        )
        for x in sequence_summaries
    )

    total_raw_primary_predictions = sum(
        int(x["raw_primary_prediction_count_all_frames"])
        for x in sequence_summaries
    )

    total_degenerate_postclip = sum(
        int(x["degenerate_postclip_count_all_frames"])
        for x in sequence_summaries
    )

    total_positive_area_predictions = sum(
        int(x["positive_area_prediction_count_all_frames"])
        for x in sequence_summaries
    )

    if (
        total_raw_primary_predictions
        != total_degenerate_postclip
        + total_positive_area_predictions
    ):
        raise RuntimeError(
            "Dataset-level D043 accounting invariant failed."
        )

    final = {
        "experiment_id": EXPERIMENT_ID,
        "status": "COMPLETE",
        "split": "UA-DETRAC Train only",
        "held_out_test_accessed": False,
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "d043_protocol_sha256":
            EXPECTED_D043_PROTOCOL_SHA256,
        "d043_policy_module_sha256":
            EXPECTED_D043_POLICY_MODULE_SHA256,
        "decision_log_sha256":
            EXPECTED_DECISION_LOG_SHA256,
        "checkpoint_sha256":
            EXPECTED_CHECKPOINT_SHA256,
        "sequence_count": int(dataset["sequence_count"]),
        "chronological_image_frames":
            total_chronological_frames,
        "evaluated_xml_present_frames":
            int(dataset["evaluated_frames"]),
        "xml_omitted_frames_processed": (
            total_chronological_frames
            - int(dataset["evaluated_frames"])
        ),
        "frames_with_predictions":
            int(dataset["frames_with_predictions"]),
        "primary_gt_count":
            int(dataset["primary_gt_count"]),
        "retained_predictions":
            int(dataset["retained_predictions"]),
        "suppressed_predictions":
            int(dataset["suppressed_predictions"]),
        "raw_primary_prediction_count_all_frames":
            total_raw_primary_predictions,
        "degenerate_postclip_count_all_frames":
            total_degenerate_postclip,
        "positive_area_prediction_count_all_frames":
            total_positive_area_predictions,
        "metrics": metrics,
        "total_inference_seconds":
            total_inference_seconds,
        "aggregate_inference_fps": (
            total_chronological_frames
            / total_inference_seconds
            if total_inference_seconds > 0 else None
        ),
        "total_runner_wall_seconds":
            total_wall_seconds,
        "run_completed_utc": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    json_dump(
        OUTPUT_ROOT / "final_metrics.json",
        final,
    )

    write_sequence_csv(sequence_summaries)

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )
    metadata["status"] = "COMPLETE"
    metadata["run_completed_utc"] = final[
        "run_completed_utc"
    ]
    json_dump(metadata_path, metadata)

    print()
    print("=" * 80)
    print("EXP034_COMPLETE")
    print("SEQUENCES=", final["sequence_count"])
    print(
        "CHRONOLOGICAL_FRAMES=",
        final["chronological_image_frames"],
    )
    print(
        "EVALUATED_XML_PRESENT_FRAMES=",
        final["evaluated_xml_present_frames"],
    )
    print(
        "XML_OMITTED_FRAMES_PROCESSED=",
        final["xml_omitted_frames_processed"],
    )
    print("PRIMARY_GT=", final["primary_gt_count"])
    print(
        "RAW_PRIMARY_PREDICTIONS=",
        final["raw_primary_prediction_count_all_frames"],
    )
    print(
        "DEGENERATE_POSTCLIP_EXCLUSIONS=",
        final["degenerate_postclip_count_all_frames"],
    )
    print(
        "POSITIVE_AREA_PREDICTIONS=",
        final["positive_area_prediction_count_all_frames"],
    )
    print("mAP50=", metrics["map50"])
    print("mAP70=", metrics["map70"])
    print("mAP75=", metrics["map75"])
    print("mAP50_95=", metrics["map50_95"])
    print(
        "AGGREGATE_INFERENCE_FPS=",
        final["aggregate_inference_fps"],
    )
    print("HELD_OUT_TEST_ACCESSED=False")
    print("=" * 80)


if __name__ == "__main__":
    main()
