import os
import json
import torch
from ultralytics import YOLO


# ============================================================
# EXP-030B LOSS REVISION EVALUATION
# D4 Domain Evaluation
# ============================================================


DATA_YAML = (
    r"configs\bdd100k_D4_ClearNight.yaml"
)


OUTPUT_DIR = (
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-030B_YOLO11s_D4_UncertaintyAware_EMA_CTTA"
    r"\Loss_Revision\Evaluation"
)


os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


MODELS = {

    "EXP001_Source":
    r"experiments\EXP-001_YOLO11s_D0_ClearDay_Train\weights\best.pt",


    "EXP030B_EMA_CTTA":
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-030B_YOLO11s_D4_UncertaintyAware_EMA_CTTA"
    r"\EXP030B_uncertainty_EMA_CTTA_student.pt",


    "EXP030B_LossRevision":
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-030B_YOLO11s_D4_UncertaintyAware_EMA_CTTA"
    r"\Loss_Revision"
    r"\EXP030B_uncertainty_consistency_CTTA_student.pt"
}


def main():

    RESULTS = {}

    print("="*60)
    print("EXP-030B LOSS REVISION D4 EVALUATION")
    print("="*60)


    for name, path in MODELS.items():

        print("\nEvaluating:")
        print(name)

        if not os.path.exists(path):
            print("Missing:")
            print(path)
            continue


        if "EXP001" in name:
            model = YOLO(path)

        else:
            print("Loading CTTA adapted weights...")

            model = YOLO(
                r"experiments\EXP-001_YOLO11s_D0_ClearDay_Train\weights\best.pt"
            )

            checkpoint = torch.load(
                path,
                map_location="cpu"
            )

            model.model.load_state_dict(
                checkpoint,
                strict=False
            )

        metrics = model.val(
            data=DATA_YAML,
            imgsz=640,
            batch=1,
            device=0,
            workers=0,
            verbose=False
        )


        result = {

            "mAP50":float(metrics.box.map50),

            "mAP50_95":float(metrics.box.map),

            "precision":float(metrics.box.mp),

            "recall":float(metrics.box.mr)

        }


        RESULTS[name] = result


        print(result)



    output_file = os.path.join(
        OUTPUT_DIR,
        "EXP030B_loss_revision_D4_results.json"
    )


    with open(
        output_file,
        "w"
    ) as f:

        json.dump(
            RESULTS,
            f,
            indent=4
        )


    print("\nSaved:")
    print(output_file)

print("\nEvaluation complete.")

if __name__ == "__main__":
    main()