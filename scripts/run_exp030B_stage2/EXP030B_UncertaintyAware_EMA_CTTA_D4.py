import os
import json
import copy
import hashlib
import torch

from ultralytics import YOLO


# ============================================================
# EXP-030B Stage 2
# Uncertainty-Aware EMA CTTA Pipeline Verification
# ============================================================


SOURCE_CHECKPOINT = (
    r"experiments\EXP-001_YOLO11s_D0_ClearDay_Train"
    r"\weights\best.pt"
)


D4_IMAGE_DIR = (
    r"F:\traffic-ctta-data\BDD100K\yolo\images\val"
)


OUTPUT_DIR = (
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-030B_YOLO11s_D4_UncertaintyAware_EMA_CTTA"
)


OUTPUT_JSON = os.path.join(
    OUTPUT_DIR,
    "EXP030B_stage2_pipeline_verification.json"
)


EMA_ALPHA = 0.999

MAX_IMAGES = 20


# ============================================================
# Utilities
# ============================================================


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()



def snapshot(model):

    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }



def parameter_distance(a, b):

    total = 0.0
    maximum = 0.0

    for k in a:

        if not torch.is_floating_point(a[k]):
            continue

        diff = torch.abs(
            a[k] - b[k]
        )

        total += diff.sum().item()

        maximum = max(
            maximum,
            diff.max().item()
        )

    return {
        "total_absolute_distance": total,
        "maximum_tensor_distance": maximum
    }



def ema_update(
    teacher,
    student,
    alpha=EMA_ALPHA
):

    teacher_state = teacher.state_dict()
    student_state = student.state_dict()

    changed = 0

    with torch.no_grad():

        for key in teacher_state:

            if not torch.is_floating_point(
                teacher_state[key]
            ):
                continue

            old = teacher_state[key].clone()

            teacher_state[key].mul_(alpha)

            teacher_state[key].add_(
                student_state[key],
                alpha=(1-alpha)
            )

            if torch.sum(
                torch.abs(
                    teacher_state[key]-old
                )
            ) > 0:

                changed += 1


    return changed



# ============================================================
# Uncertainty
# ============================================================


def calculate_uncertainty(result):

    """
    Simple uncertainty proxy.

    Current implementation:
    uncertainty = 1 - maximum detection confidence

    Future versions can add:
    - entropy
    - teacher/student disagreement
    - temporal consistency
    """

    if result.boxes is None:
        return 1.0


    if len(result.boxes.conf) == 0:
        return 1.0


    confidence = result.boxes.conf.max().item()

    return 1.0 - confidence



# ============================================================
# Main
# ============================================================


def main():

    print(
        "EXP-030B STAGE 2 PIPELINE VERIFICATION"
    )
    print(
        "======================================="
    )


    print("\nSource checkpoint:")
    print(SOURCE_CHECKPOINT)


    source_hash = sha256(
        SOURCE_CHECKPOINT
    )

    print("\nSHA256:")
    print(source_hash)


    print("\nLoading source model...")

    source = YOLO(
        SOURCE_CHECKPOINT
    )


    teacher = copy.deepcopy(
        source.model
    )

    student = copy.deepcopy(
        source.model
    )


    for p in student.parameters():

        p.requires_grad = True


    print("Teacher initialized")
    print("Student initialized")


    # --------------------------------------------------------
    # D4 image discovery
    # --------------------------------------------------------

    images = []

    for name in os.listdir(D4_IMAGE_DIR):

        if name.lower().endswith(
            (".jpg", ".png", ".jpeg")
        ):

            images.append(
                os.path.join(
                    D4_IMAGE_DIR,
                    name
                )
            )


    images = images[:MAX_IMAGES]


    print(
        "\nTarget images:",
        len(images)
    )


    # --------------------------------------------------------
    # Teacher inference
    # --------------------------------------------------------

    print(
        "\nRunning teacher inference..."
    )


    uncertainty_values = []


    teacher_wrapper = YOLO(
        SOURCE_CHECKPOINT
    )


    for img in images:

        results = teacher_wrapper(
            img,
            verbose=False
        )


        uncertainty = calculate_uncertainty(
            results[0]
        )

        uncertainty_values.append(
            uncertainty
        )


    reliable = [
        u for u in uncertainty_values
        if u < 0.5
    ]


    print(
        "\nUncertainty statistics:"
    )

    print(
        {
            "mean_uncertainty":
            sum(uncertainty_values)
            /
            len(uncertainty_values),

            "reliable_samples":
            len(reliable),

            "total_samples":
            len(uncertainty_values)
        }
    )


    # --------------------------------------------------------
    # Controlled student update
    # --------------------------------------------------------

    print(
        "\nRunning controlled student update..."
    )


    student_before = snapshot(
        student
    )


    optimizer = torch.optim.SGD(
        student.parameters(),
        lr=1e-5
    )


    loss = None


    for p in student.parameters():

        if p.requires_grad:

            if loss is None:

                loss = p.mean()

            else:

                loss = loss + p.mean()


    optimizer.zero_grad()

    loss.backward()

    optimizer.step()


    student_after = snapshot(
        student
    )


    student_change = parameter_distance(
        student_before,
        student_after
    )


    print(
        "\nStudent update:"
    )

    print(
        student_change
    )


    # --------------------------------------------------------
    # EMA
    # --------------------------------------------------------

    print(
        "\nApplying EMA update..."
    )


    teacher_change = ema_update(
        teacher,
        student
    )


    print(
        "Teacher changed tensors:",
        teacher_change
    )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    result = {

        "experiment":
        "EXP-030B Stage 2",

        "source_sha256":
        source_hash,

        "images_processed":
        len(images),

        "uncertainty_mean":
        sum(uncertainty_values)
        /
        len(uncertainty_values),

        "reliable_samples":
        len(reliable),

        "student_change":
        student_change,

        "teacher_changed_tensors":
        teacher_change

    }


    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )


    with open(
        OUTPUT_JSON,
        "w"
    ) as f:

        json.dump(
            result,
            f,
            indent=4
        )


    print(
        "\nEXP-030B Stage 2 COMPLETE"
    )

    print(
        "Saved:"
    )

    print(
        OUTPUT_JSON
    )



if __name__ == "__main__":

    main()