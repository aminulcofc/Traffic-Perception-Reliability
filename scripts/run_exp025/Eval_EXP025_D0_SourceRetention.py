from pathlib import Path
import hashlib
import json

from ultralytics import YOLO


CHECKPOINT = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-025_YOLO11s_D4_ReliabilityFeatureConsistency_NeckCV3"
    r"\EXP-025_ReliabilityFeatureConsistency_NeckCV3_clean_fp32.pt"
)


DATA = (
    "configs/"
    "bdd100k_D0_ClearDay.yaml"
)


PROJECT = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-027_YOLO11s_D0_ReliabilityFeatureConsistency_NeckCV3_SourceRetention"
)


RESULT = PROJECT / "EXP027_D0_SourceRetention_evaluation.json"


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest().upper()


def main():

    print("EXP-027 FULL PRECISION D0 SOURCE RETENTION")
    print("==========================================")

    if PROJECT.exists():

        existing = list(PROJECT.iterdir())

        if existing:
            raise RuntimeError(
                "Output folder is not empty."
            )


    checkpoint_hash = sha256(CHECKPOINT)

    print()
    print("Checkpoint:")
    print(CHECKPOINT)

    print()
    print("SHA256:")
    print(checkpoint_hash)


    print()
    print("Loading model...")

    model = YOLO(
        str(CHECKPOINT)
    )


    print()
    print("Starting D0 validation...")


    metrics = model.val(

        data=DATA,

        imgsz=640,

        batch=8,

        device=0,

        workers=2,

        split="val",

        plots=True,

        save_json=False,

        project=str(PROJECT),

        name="EXP027_D0_eval",

        exist_ok=False,

        verbose=False
    )


    result = {

        "checkpoint": str(CHECKPOINT),

        "checkpoint_sha256": checkpoint_hash,

        "dataset": DATA,

        "precision": float(metrics.box.mp),

        "recall": float(metrics.box.mr),

        "mAP50": float(metrics.box.map50),

        "mAP50_95": float(metrics.box.map),

        "class_maps": [
            float(x)
            for x in metrics.box.maps
        ],

        "ground_truth_use":
            "evaluation only",

        "adaptation_performed":
            False,

        "parameter_update":
            False,

        "hyperparameter_retuning":
            False
    }


    PROJECT.mkdir(
        parents=True,
        exist_ok=True
    )


    RESULT.write_text(
        json.dumps(
            result,
            indent=2
        ),
        encoding="utf-8"
    )


    print()
    print("# RESULT")
    print()

    print(
        "Precision:",
        result["precision"]
    )

    print(
        "Recall:",
        result["recall"]
    )

    print(
        "mAP50:",
        result["mAP50"]
    )

    print(
        "mAP50-95:",
        result["mAP50_95"]
    )


    print()
    print("Evaluation complete.")
    print("Saved:")
    print(RESULT)



if __name__ == "__main__":

    main()