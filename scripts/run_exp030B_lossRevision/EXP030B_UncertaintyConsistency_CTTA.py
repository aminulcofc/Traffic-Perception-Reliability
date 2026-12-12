import os
import copy
import csv
import hashlib

from PIL import Image
from torchvision import transforms

import torch
import torch.nn.functional as F
from ultralytics import YOLO


# ============================================================
# EXP-030B LOSS REVISION
# Uncertainty Weighted Teacher-Student Consistency CTTA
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
    r"\Loss_Revision"
)


OUTPUT_MODEL = os.path.join(
    OUTPUT_DIR,
    "EXP030B_uncertainty_consistency_CTTA_student.pt"
)


LOG_FILE = os.path.join(
    OUTPUT_DIR,
    "EXP030B_loss_revision_log.csv"
)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMA_ALPHA = 0.999

MAX_IMAGES = 100

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((640,640)),
    transforms.ToTensor()
])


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

            if torch.is_floating_point(t) and s.shape == t.shape:

                t.copy_(
                    alpha * t +
                    (1-alpha) * s.to(t.device)
                )



# ============================================================
# FREEZE POLICY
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
# EXTRACT DIFFERENTIABLE OUTPUT
# ============================================================

def extract_tensor(output, require_grad=False):

    # Dictionary output
    if isinstance(output, dict):

        if "scores" in output:
            tensor = output["scores"]

            if require_grad:
                if tensor.requires_grad:
                    return tensor
            else:
                return tensor


        for value in output.values():

            if torch.is_tensor(value):

                if require_grad:
                    if value.requires_grad:
                        return value
                else:
                    return value


    # list / tuple output
    if isinstance(output, (list, tuple)):

        for item in output:

            if torch.is_tensor(item):

                if require_grad:
                    if item.requires_grad:
                        return item
                else:
                    return item


    if torch.is_tensor(output):
        return output


    raise RuntimeError(
        "No suitable tensor found in YOLO output"
    )



# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "EXP-030B LOSS REVISION"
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


    print("\nLoading model...")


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
        "Target images:",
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
                "reliability",
                "loss",
                "student_update"
            ]
        )


        for idx, img in enumerate(images):

            print(
                f"Processing {idx+1}/{len(images)}"
            )


            image = Image.open(img).convert("RGB")

            dummy_input = IMAGE_TRANSFORM(image)

            dummy_input = dummy_input.unsqueeze(0).to(DEVICE)

            print(
                "Input image tensor:",
                dummy_input.shape,
                dummy_input.min().item(),
                dummy_input.max().item()
            )


            # Teacher feature target

            with torch.no_grad():

                teacher_output = teacher(
                    dummy_input
                )

                teacher_tensor = extract_tensor(
                    teacher_output,
                    require_grad=False
                ).detach()



            # Student forward

            student.train()


            student_output = student(
                dummy_input
            )


            student_tensor = extract_tensor(
                student_output,
                require_grad=True
            )

            print(
                "Student tensor requires_grad:",
                student_tensor.requires_grad
            )

            print(
                "Student tensor grad_fn:",
                student_tensor.grad_fn
            )



            # Align YOLO detection outputs
            # Use common channel dimension

            min_channels = min(
                student_tensor.shape[1],
                teacher_tensor.shape[1]
            )

            student_cls = student_tensor[:, :min_channels, :]

            teacher_cls = teacher_tensor[:, :min_channels, :].detach()


            consistency_loss = F.mse_loss(
                student_cls,
                teacher_cls
            )

            # safety check
            if not student_cls.requires_grad:
                print("WARNING: student output has no gradient")


            reliability = 1.0


            loss = (
                reliability *
                consistency_loss
            )


            if not loss.requires_grad:

                print(
                    "No gradient, skip"
                )

                continue



            before = sum(
                p.detach().abs().sum()
                for p in student.parameters()
                if p.requires_grad
            )


            optimizer.zero_grad()

            loss.backward()

            optimizer.step()


            after = sum(
                p.detach().abs().sum()
                for p in student.parameters()
                if p.requires_grad
            )


            delta = (
                after-before
            ).item()


            ema_update(
                student,
                teacher,
                EMA_ALPHA
            )


            writer.writerow(
                [
                    idx,
                    reliability,
                    float(loss.item()),
                    delta
                ]
            )


    torch.save(
        student.state_dict(),
        OUTPUT_MODEL
    )


    print("\nSaved:")
    print(OUTPUT_MODEL)

    print(
        "\nEXP-030B LOSS REVISION COMPLETE"
    )



if __name__ == "__main__":

    main()