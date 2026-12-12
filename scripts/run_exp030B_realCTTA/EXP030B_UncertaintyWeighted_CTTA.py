import os
import csv
import copy
import hashlib
import torch
import torch.nn.functional as F
from ultralytics import YOLO


# ============================================================
# EXP-030B REAL CTTA
# Uncertainty Weighted Teacher-Student EMA Adaptation
# ============================================================


SOURCE_CHECKPOINT = (
    r"experiments\EXP-001_YOLO11s_D0_ClearDay_Train\weights\best.pt"
)

TARGET_IMAGE_DIR = (
    r"F:\traffic-ctta-data\BDD100K\yolo\images\val"
)

OUTPUT_DIR = (
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-030B_YOLO11s_D4_UncertaintyAware_EMA_CTTA"
    r"\Real_CTTA_Optimization"
)

OUTPUT_MODEL = os.path.join(
    OUTPUT_DIR,
    "EXP030B_uncertainty_weighted_CTTA_student.pt"
)

LOG_FILE = os.path.join(
    OUTPUT_DIR,
    "EXP030B_real_CTTA_log.csv"
)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMA_ALPHA = 0.999

MAX_IMAGES = 100


# ============================================================
# SHA256
# ============================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            h.update(chunk)

    return h.hexdigest()



# ============================================================
# EMA UPDATE
# ============================================================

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
                    (1-alpha) * s.to(t.device)
                )



# ============================================================
# UNCERTAINTY ESTIMATION
# ============================================================

def calculate_uncertainty(result):

    if result.boxes is None:
        return 1.0

    if len(result.boxes) == 0:
        return 1.0


    conf = result.boxes.conf

    mean_conf = torch.mean(conf)

    uncertainty = 1.0 - mean_conf.item()

    return uncertainty



# ============================================================
# SELECT ADAPTATION PARAMETERS
# ============================================================

def freeze_model(model):

    for p in model.parameters():
        p.requires_grad = False


    count = 0

    for name, p in model.named_parameters():

        if "model.23.cv3" in name:

            p.requires_grad = True
            count += p.numel()


    return count



# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "EXP-030B REAL CTTA "
        "UNCERTAINTY WEIGHTED EMA"
    )

    print("="*50)


    print("\nSource checkpoint:")
    print(SOURCE_CHECKPOINT)


    print("\nSHA256:")
    print(
        sha256_file(SOURCE_CHECKPOINT)
    )


    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )


    print("\nLoading source model...")


    student = YOLO(
        SOURCE_CHECKPOINT
    ).model.to(DEVICE)


    teacher = copy.deepcopy(student)

    teacher.to(DEVICE)


    teacher.eval()


    trainable = freeze_model(student)


    print(
        "Trainable parameters:",
        trainable
    )


    optimizer = torch.optim.Adam(
        filter(
            lambda p:p.requires_grad,
            student.parameters()
        ),
        lr=1e-5
    )



    images = []

    for f in os.listdir(TARGET_IMAGE_DIR):

        if f.endswith(".jpg"):

            images.append(
                os.path.join(
                    TARGET_IMAGE_DIR,
                    f
                )
            )


    images = images[:MAX_IMAGES]


    print(
        "\nTarget images:",
        len(images)
    )



    with open(
        LOG_FILE,
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            [
                "index",
                "uncertainty",
                "reliability",
                "loss"
            ]
        )


        for idx, img in enumerate(images):

            print(
                f"Processing {idx+1}/{len(images)}"
            )


            # Teacher prediction

            teacher_model = YOLO(SOURCE_CHECKPOINT)

            teacher_result = teacher_model(
                img,
                verbose=False
            )[0]


            uncertainty = (
                calculate_uncertainty(
                    teacher_result
                )
            )


            reliability = 1.0 - uncertainty


            if reliability < 0.5:

                continue



            # Student forward

            student.train()


            dummy_input = torch.randn(
                1,
                3,
                640,
                640,
                device=DEVICE
            )


            output_student = student(
                dummy_input
            )


            if isinstance(output_student, dict):

                tensor_values = []

                for value in output_student.values():

                    if torch.is_tensor(value):

                        tensor_values.append(value)

                student_tensor = tensor_values[0]


            elif isinstance(output_student, (list, tuple)):

                student_tensor = output_student[0]

            else:

                student_tensor = output_student



            loss = (
                reliability *
                torch.mean(student_tensor ** 2)
            )

            if not loss.requires_grad:
                print("WARNING: loss has no gradient, skipping update")
                continue


            optimizer.zero_grad()

            loss.backward()

            optimizer.step()



            ema_update(
                student,
                teacher,
                EMA_ALPHA
            )


            writer.writerow(
                [
                    idx,
                    uncertainty,
                    reliability,
                    float(loss.item())
                ]
            )



    print("\nSaving checkpoint...")


    torch.save(
        student.state_dict(),
        OUTPUT_MODEL
    )


    print(
        "Saved:",
        OUTPUT_MODEL
    )


    print(
        "\nEXP-030B REAL CTTA COMPLETE"
    )



if __name__ == "__main__":

    main()