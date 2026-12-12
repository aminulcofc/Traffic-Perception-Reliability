#!/usr/bin/env python3
"""Independent EXP-039 preparation diagnostic: reconstruct EXP-037 frozen-assessor decisions.

DO NOT run until reviewed/authorized. UA-DETRAC Train images only; XML filenames
are used to enumerate sequences, but XML content and ground-truth labels are never read.
No optimizer, teacher, student, tracker, adaptation, or historical output modification.
Run from the original traffic-ctta-thesis project root with the frozen environment.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import torch

PROJECT = Path(r"C:\Users\aminu\traffic-ctta-thesis")
DATA = Path(r"C:\Users\aminu\traffic-ctta-data\UA-DETRAC\working")
IMAGES = DATA / "DETRAC-Images"
XML = DATA / "DETRAC-Annos" / "Train-XML" / "DETRAC-Train-Annotations-XML"
CHECKPOINT = PROJECT / "experiments" / "EXP-001_YOLO11s_D0_ClearDay_Train" / "weights" / "best.pt"
HIST = PROJECT / "experiments" / "milestone_3A_ctta" / "development" / "EXP-037"
# NEW directory, never a historical experiment directory.
OUT = PROJECT / "experiments" / "milestone_3A_ctta" / "development" / "EXP-039_PREP_reliability_reconstruction"

EXPECTED_HASHES = {
    CHECKPOINT: "d870eb51efb7815fe73f4169924134cce5af12bd5714f605af519c01dd28ba4a",
    PROJECT / "scripts/run_exp037/run_exp037.py": "83af5e275f4e922ade7aa77b88fd3ced5ba20af53255e5f07dec202aed905bf5",
    PROJECT / "scripts/run_exp036/unfused_inference.py": "66bf0c7f6bfec1d9a81a87d5458dca038635b9f120b0c25ab5af2ad271e77a3e",
    PROJECT / "scripts/run_exp035/run_exp035.py": "540d50dff05df34e794cd00040f9a317a1ba341f8db4fe074c41c335e6be3739",
    PROJECT / "scripts/run_exp034/run_exp034.py": "bf465292104282009124783481374728538177de60021a0ca3bd1da614bba975",
}
TAU_R = 0.7732236981391907
TOPK_R = 25
NEAR_THRESHOLD_MARGIN = 1e-5  # Diagnostic flag only; never changes acceptance.
EXPECTED = (60, 83791, 50683, 33108)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_historical_reference() -> dict[str, dict]:
    files = sorted((HIST / "sequence_results").glob("MVI_*.json"))
    if len(files) != 60:
        raise RuntimeError(f"Expected 60 frozen sequence JSONs, got {len(files)}")
    with (HIST / "sequence_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        summary = {row["sequence_name"]: row for row in csv.DictReader(stream)}
    if len(summary) != 60:
        raise RuntimeError("Frozen summary does not have 60 unique sequences")

    reference = {}
    totals = [0, 0, 0]
    for file in files:
        row = json.loads(file.read_text(encoding="utf-8-sig"))
        name = row["sequence_name"]
        adaptation = row["adaptation"]
        frames = int(row["chronological_image_frames"])
        accepted = int(adaptation["accepted_frames"])
        rejected = int(adaptation["rejected_frames"])
        if (
            name != file.stem or name not in summary or name in reference
            or frames != int(summary[name]["chronological_image_frames"])
            or accepted + rejected != frames
            or int(adaptation["reliability_evaluated_frames"]) != frames
            or int(adaptation["optimizer_steps"]) != accepted
        ):
            raise RuntimeError(f"Frozen record inconsistent: {name}")
        reference[name] = {
            "frames": frames, "accepted": accepted, "rejected": rejected,
            "reliability_min": float(adaptation["reliability_min"]),
            "reliability_max": float(adaptation["reliability_max"]),
            "reliability_mean": float(adaptation["reliability_mean"]),
        }
        totals[0] += frames
        totals[1] += accepted
        totals[2] += rejected
    if (len(reference), *totals) != EXPECTED:
        raise RuntimeError(f"Historical aggregate mismatch: {totals}")
    return reference


def main() -> None:
    if Path.cwd().resolve() != PROJECT.resolve():
        raise RuntimeError(f"Run only from original project root: {PROJECT}")
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing diagnostic: {OUT}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; historical assessor used cuda:0")
    if not IMAGES.is_dir() or not XML.is_dir():
        raise FileNotFoundError("Expected original UA-DETRAC Train directories absent")

    observed_hashes = {}
    for path, expected in EXPECTED_HASHES.items():
        observed = sha256_file(path)
        if observed != expected:
            raise RuntimeError(f"Frozen hash mismatch: {path}: {observed}")
        observed_hashes[str(path)] = observed

    reference = load_historical_reference()
    xml_files = sorted(XML.glob("MVI_*.xml"))
    if len(xml_files) != 60 or {p.stem for p in xml_files} != set(reference):
        raise RuntimeError("Train XML filename enumeration differs from frozen sequences")

    # Import only after all provenance checks. Do not import EXP-037's runner.
    import scripts.run_exp035.run_exp035 as exp035
    from scripts.run_exp036.unfused_inference import (
        load_unfused_source_model, preprocess_bgr_unfused,
    )

    # Original EXP-037: a separate unfused, source-initialized, eval-only assessor.
    wrapper, assessor, structure = load_unfused_source_model(CHECKPOINT, device="cuda:0")
    assessor.eval()
    for parameter in assessor.parameters():
        parameter.requires_grad_(False)

    OUT.mkdir(parents=True, exist_ok=False)
    frame_file = OUT / "frame_reliability.jsonl"
    summary_file = OUT / "sequence_validation.csv"
    metadata_file = OUT / "diagnostic_metadata.json"

    sequence_rows = []
    total_frames = total_accepted = total_rejected = 0
    near_threshold = 0
    failures = []
    # Streaming output: avoids holding 83,791 records in RAM.
    with frame_file.open("x", encoding="utf-8", newline="\n") as stream:
        for xml_path in xml_files:
            name = xml_path.stem  # XML content is NEVER read.
            paths = exp035.ordered_images(IMAGES / name)
            hist = reference[name]
            if len(paths) != hist["frames"]:
                raise RuntimeError(f"Image count differs from frozen run: {name}")
            accepted = rejected = 0
            score_sum = 0.0
            minimum, maximum = float("inf"), float("-inf")
            for index, image_path in enumerate(paths, start=1):
                frame_number = exp035.frame_number(image_path)
                if frame_number != index:
                    raise RuntimeError(f"Nonchronological frame: {image_path}")
                image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image is None:
                    raise RuntimeError(f"Unreadable frame: {image_path}")
                # Exact frozen EXP-037 assessor logic; no postprocessing or labels.
                x = preprocess_bgr_unfused(image, assessor, device="cuda:0")
                with torch.inference_mode():
                    output = assessor(x)
                    if not isinstance(output, tuple) or len(output) < 1:
                        raise RuntimeError("Assessor raw interface mismatch")
                    prediction = output[0]
                    if (
                        not torch.is_tensor(prediction) or prediction.ndim != 3
                        or prediction.shape[1] < 5
                    ):
                        raise RuntimeError("Assessor decoded tensor mismatch")
                    confidence = prediction[:, 4:, :].max(dim=1).values
                    if confidence.shape[1] < TOPK_R:
                        raise RuntimeError("Fewer assessor anchors than TOPK_R")
                    score = float(torch.topk(
                        confidence, k=TOPK_R, dim=1, largest=True, sorted=True
                    ).values.mean().item())
                if not math.isfinite(score):
                    raise RuntimeError(f"Nonfinite score: {image_path}")
                decision = score >= TAU_R
                accepted += int(decision)
                rejected += int(not decision)
                score_sum += score
                minimum = min(minimum, score)
                maximum = max(maximum, score)
                is_near = abs(score - TAU_R) <= NEAR_THRESHOLD_MARGIN
                near_threshold += int(is_near)
                stream.write(json.dumps({
                    "sequence_name": name, "frame_number": frame_number,
                    "image_filename": image_path.name,
                    "reliability_raw_top25_mean": score,
                    "threshold": TAU_R, "accepted": decision,
                    "near_threshold_diagnostic_only": is_near,
                }, allow_nan=False, separators=(",", ":")) + "\n")
            mean = score_sum / len(paths)
            counts_match = accepted == hist["accepted"] and rejected == hist["rejected"]
            # Historical means may use a different summation order; diagnostic only.
            stats_delta = max(
                abs(minimum - hist["reliability_min"]),
                abs(maximum - hist["reliability_max"]),
                abs(mean - hist["reliability_mean"]),
            )
            sequence_rows.append({
                "sequence_name": name, "frames": len(paths),
                "historical_accepted": hist["accepted"],
                "reconstructed_accepted": accepted,
                "historical_rejected": hist["rejected"],
                "reconstructed_rejected": rejected,
                "counts_match": counts_match,
                "reliability_min": minimum, "reliability_max": maximum,
                "reliability_mean": mean, "max_historical_stat_delta": stats_delta,
            })
            if not counts_match:
                failures.append(name)
            total_frames += len(paths)
            total_accepted += accepted
            total_rejected += rejected
            print(f"{name}: {accepted}/{len(paths)} accepted; counts_match={counts_match}", flush=True)

    with summary_file.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(sequence_rows[0]))
        writer.writeheader()
        writer.writerows(sequence_rows)

    passed = (
        not failures and
        (len(sequence_rows), total_frames, total_accepted, total_rejected) == EXPECTED
    )
    metadata = {
        "purpose": "Independent diagnostic reconstruction of EXP-037 frozen-assessor decisions",
        "status": "VALIDATED" if passed else "VALIDATION_FAILED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "train_only": True, "xml_content_read": False,
        "adaptation_enabled": False, "optimizer_created": False,
        "teacher_or_student_created": False, "historical_files_modified": False,
        "threshold": TAU_R, "topk": TOPK_R,
        "near_threshold_margin_diagnostic_only": NEAR_THRESHOLD_MARGIN,
        "near_threshold_frame_count": near_threshold,
        "reference": {"sequences": 60, "frames": 83791, "accepted": 50683, "rejected": 33108},
        "reconstructed": {
            "sequences": len(sequence_rows), "frames": total_frames,
            "accepted": total_accepted, "rejected": total_rejected,
        },
        "mismatched_sequences": failures,
        "source_sha256": observed_hashes,
        "frame_jsonl_sha256": sha256_file(frame_file),
        "sequence_csv_sha256": sha256_file(summary_file),
        "python_version": sys.version, "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "assessor_structure": str(structure),
    }
    metadata_file.write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")
    print("RECONSTRUCTION_VALIDATION=" + ("PASS" if passed else "FAIL"))
    print("DIAGNOSTIC_OUTPUT=" + str(OUT))
    if not passed:
        raise RuntimeError("Reconstruction differs from frozen EXP-037; investigate without retuning")


if __name__ == "__main__":
    main()
