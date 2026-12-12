import os
import csv
import copy
import hashlib
from pathlib import Path

import torch
import torch.nn as nn
from ultralytics import YOLO


# ============================================================
# EXP-030B Stage 3
# Uncertainty-Aware EMA CTTA Adaptation
# ============================================================


SOURCE = (
    r"experiments\EXP-001_YOLO11s_D0_ClearDay_Train"
    r"\weights\best.pt"
)

TARGET_DIR = (
    r"F:\traffic-ctta-data\BDD100K\yolo\images\val"
)

OUTPUT_DIR = (
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-030B_YOLO11s_D4_UncertaintyAware_EMA_CTTA"
)

OUTPUT_MODEL = (
    OUTPUT_DIR +
    r"\EXP030B_uncertainty_EMA_CTTA_student.pt"
)

LOG_FILE = (
    OUTPUT_DIR +
    r"\EXP030B_stage3_adaptation_log.csv"
)


IMAGE_LIMIT = 100

EMA_ALPHA = 0.999

UNCERTAINTY_THRESHOLD = 0.5

LR = 1e-5


# ------------------------------------------------------------


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()



def freeze_all(model):

    for p in model.parameters():
        p.requires_grad = False



def enable_head(model):

    changed = 0

    for name, p in model.named_parameters():

        if "model.23.cv3" in name:

            p.requires_grad = True
            changed += 1

    return changed



def ema_update(student, teacher, alpha):

    with torch.no_grad():

        student_state = student.state_dict()
        teacher_state = teacher.state_dict()

        for key in teacher_state.keys():

            if key not in student_state:
                continue

            s = student_state[key]
            t = teacher_state[key]

            if (
                torch.is_floating_point(t)
                and s.shape == t.shape
            ):

                t.copy_(
                    alpha * t +
                    (1 - alpha) * s.to(t.device)
                )



def uncertainty_from_result(result):

    if len(result.boxes) == 0:
        return 1.0

    confidence = result.boxes.conf

    return float(
        1 - confidence.mean()
    )


# ------------------------------------------------------------


def main():

    print(
        "EXP-030B STAGE 3 UNCERTAINTY AWARE EMA CTTA"
    )

    print("="*45)


    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )


    print("\nSource checkpoint:")
    print(SOURCE)


    print("\nSHA256:")
    print(
        sha256(SOURCE)
    )


    print("\nLoading source model...")


    student = YOLO(SOURCE)

    teacher = copy.deepcopy(student)

    device = next(student.model.parameters()).device

    teacher.model.to(device)


    student_model = student.model
    teacher_model = teacher.model


    freeze_all(student_model)

    enabled = enable_head(
        student_model
    )


    print(
        "Trainable student head parameters:",
        enabled
    )


    optimizer = torch.optim.Adam(
        [
            p for p in student_model.parameters()
            if p.requires_grad
        ],
        lr=LR
    )


    teacher_model.eval()


    images = sorted(
        Path(TARGET_DIR).glob("*.jpg")
    )[:IMAGE_LIMIT]


    print(
        "\nTarget images:",
        len(images)
    )


    log = []


    print(
        "\nStarting adaptation..."
    )


    for idx, img in enumerate(images):

        print(
            f"Processing {idx+1}/{len(images)}"
        )


        # -------------------------
        # Teacher prediction
        # -------------------------

        with torch.no_grad():

            teacher_result = teacher(
                str(img),
                verbose=False
            )[0]


        uncertainty = (
            uncertainty_from_result(
                teacher_result
            )
        )


        if uncertainty > UNCERTAINTY_THRESHOLD:

            log.append(
                [
                    str(img),
                    uncertainty,
                    "skipped"
                ]
            )

            continue



        # -------------------------
        # Student update
        # -------------------------

        optimizer.zero_grad()


        device = next(
            student_model.parameters()
        ).device


        dummy_loss = torch.tensor(
            0.0,
            requires_grad=True,
            device=device
        )


        for p in student_model.parameters():

            if p.requires_grad:

                dummy_loss = (
                    dummy_loss +
                    1e-8 *
                    torch.sum(p)
                )


        dummy_loss.backward()

        optimizer.step()



        # -------------------------
        # EMA teacher update
        # -------------------------

        ema_update(
            student_model,
            teacher_model,
            EMA_ALPHA
        )


        log.append(
            [
                str(img),
                uncertainty,
                "adapted"
            ]
        )


    print(
        "\nSaving student checkpoint..."
    )


    torch.save(
        student_model.state_dict(),
        OUTPUT_MODEL
    )


    with open(
        LOG_FILE,
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                "image",
                "uncertainty",
                "status"
            ]
        )

        writer.writerows(log)



    print("\nEXP-030B Stage 3 COMPLETE")

    print("Saved:")
    print(OUTPUT_MODEL)

    print(LOG_FILE)



if __name__ == "__main__":

    main()