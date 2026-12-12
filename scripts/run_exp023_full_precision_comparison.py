from pathlib import Path
import hashlib
import json

from ultralytics import YOLO


SOURCE = Path(
    r"experiments\EXP-001_YOLO11s_D0_ClearDay_Train"
    r"\weights\best.pt"
)

ADAPTED = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-022_YOLO11s_D4_BlendedPseudoConsistency_cv3"
    r"\EXP-022_BlendedPseudoConsistency_cv3_fp32.pt"
)

DATA = "configs/bdd100k_D4_ClearNight.yaml"

PROJECT = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-023_full_precision_audit"
)

RESULT_JSON = PROJECT / "full_precision_comparison.json"

EXPECTED_SOURCE_HASH = (
    "D870EB51EFB7815FE73F4169924134CCE5AF12BD5714F605AF519C01DD28BA4A"
)

EXPECTED_ADAPTED_HASH = (
    "26774BEF2DB48B69B907280575E8656D57FE7AD79577D56FF32D50C3DF76666C"
)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest().upper()


def evaluate(path, name):

    model = YOLO(str(path))

    metrics = model.val(
        data=DATA,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        split="val",
        plots=False,
        save_json=False,
        project=str(PROJECT),
        name=name,
        exist_ok=False,
        verbose=False
    )

    return {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map5095": float(metrics.box.map),
        "class_maps": [
            float(x)
            for x in metrics.box.maps
        ]
    }


def main():

    print("FULL-PRECISION D4 COMPARISON AUDIT")
    print("==================================")

    if PROJECT.exists():
        raise RuntimeError(
            f"Audit output already exists: {PROJECT}"
        )

    source_hash = sha256(SOURCE)
    adapted_hash = sha256(ADAPTED)

    print("Source SHA256:")
    print(source_hash)

    print("Adapted SHA256:")
    print(adapted_hash)

    if source_hash != EXPECTED_SOURCE_HASH:
        raise RuntimeError(
            "Unexpected source checkpoint hash."
        )

    if adapted_hash != EXPECTED_ADAPTED_HASH:
        raise RuntimeError(
            "Unexpected EXP-022 checkpoint hash."
        )


    print()
    print("=== SOURCE EVALUATION ===")

    source_result = evaluate(
        SOURCE,
        "SOURCE_EXP001_D4_full_precision"
    )


    print()
    print("=== EXP-022 EVALUATION ===")

    adapted_result = evaluate(
        ADAPTED,
        "EXP022_D4_full_precision"
    )


    delta = (
        adapted_result["map5095"]
        - source_result["map5095"]
    )

    delta50 = (
        adapted_result["map50"]
        - source_result["map50"]
    )


    print()
    print("FULL-PRECISION RESULTS")
    print("======================")

    for label, result in [
        ("SOURCE", source_result),
        ("EXP022", adapted_result),
    ]:

        print()
        print(label)

        print(
            "Precision:",
            repr(result["precision"])
        )

        print(
            "Recall:",
            repr(result["recall"])
        )

        print(
            "mAP50:",
            repr(result["map50"])
        )

        print(
            "mAP50-95:",
            repr(result["map5095"])
        )

        print("Class mAP50-95:")

        for cls_idx, value in enumerate(
            result["class_maps"]
        ):
            print(
                f"  class {cls_idx}:",
                repr(value)
            )


    print()
    print("EXACT COMPARISON")
    print("================")

    print(
        "EXP022 - SOURCE mAP50-95:",
        repr(delta)
    )

    print(
        "EXP022 - SOURCE mAP50:",
        repr(delta50)
    )

    print(
        "EXP022 > SOURCE:",
        adapted_result["map5095"]
        > source_result["map5095"]
    )

    print(
        "EXP022 == SOURCE:",
        adapted_result["map5095"]
        == source_result["map5095"]
    )

    print(
        "EXP022 < SOURCE:",
        adapted_result["map5095"]
        < source_result["map5095"]
    )


    record = {
        "source_checkpoint": str(SOURCE),
        "source_sha256": source_hash,
        "adapted_checkpoint": str(ADAPTED),
        "adapted_sha256": adapted_hash,
        "dataset": DATA,
        "source": source_result,
        "exp022": adapted_result,
        "delta_map5095": delta,
        "delta_map50": delta50,
        "exp022_gt_source": (
            adapted_result["map5095"]
            > source_result["map5095"]
        ),
        "ground_truth_use": "evaluation only",
        "adaptation_performed": False,
        "parameter_update": False,
        "hyperparameter_retuning": False
    }

    RESULT_JSON.write_text(
        json.dumps(
            record,
            indent=2
        ),
        encoding="utf-8"
    )


    print()
    print("AUDIT STATUS")
    print("------------")

    print("Ground-truth used: evaluation only")
    print("Adaptation performed: NO")
    print("Parameter update: NO")
    print("Hyperparameter retuning: NO")

    print()
    print(
        "Machine-readable result:",
        RESULT_JSON
    )


if __name__ == "__main__":
    main()
