import os
import json
import copy
import hashlib
import torch
from ultralytics import YOLO


# ============================================================
# EXP-030B Stage 1
# Uncertainty-Aware EMA CTTA Framework Verification
# ============================================================


SOURCE_CHECKPOINT = (
    r"experiments\EXP-001_YOLO11s_D0_ClearDay_Train"
    r"\weights\best.pt"
)


OUTPUT_DIR = (
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-030B_YOLO11s_D4_UncertaintyAware_EMA_CTTA"
)


OUTPUT_JSON = os.path.join(
    OUTPUT_DIR,
    "EXP030B_stage1_framework_verification.json"
)


EMA_ALPHA = 0.999


# ============================================================
# Utility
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


# ============================================================
# EMA Update
# ============================================================

def ema_update(
    teacher,
    student,
    alpha=EMA_ALPHA
):

    teacher_state = teacher.state_dict()
    student_state = student.state_dict()

    changed = 0
    total_delta = 0.0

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

            delta = torch.abs(
                teacher_state[key] - old
            )

            if torch.sum(delta) > 0:
                changed += 1

            total_delta += delta.sum().item()


    return {
        "changed_tensors": changed,
        "total_absolute_delta": total_delta
    }


# ============================================================
# Main
# ============================================================

def main():

    print(
        "EXP-030B STAGE 1 FRAMEWORK VERIFICATION"
    )
    print(
        "========================================"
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


    teacher_before = snapshot(
        teacher
    )


    student_before = snapshot(
        student
    )


    # --------------------------------------------------------
    # Controlled student perturbation
    # --------------------------------------------------------

    print(
        "\nRunning controlled student update..."
    )


    optimizer = torch.optim.SGD(
        student.parameters(),
        lr=1e-5
    )


    dummy_loss = None

    for p in student.parameters():

        if p.requires_grad:

            if dummy_loss is None:
                dummy_loss = p.mean()
            else:
                dummy_loss = dummy_loss + p.mean()


    if dummy_loss is None:
        raise RuntimeError(
            "No trainable student parameters found."
        )


    optimizer.zero_grad()

    dummy_loss.backward()

    optimizer.step()


    student_after = snapshot(
        student
    )


    student_delta = parameter_distance(
        student_before,
        student_after
    )


    print(
        "\nStudent update:"
    )
    print(student_delta)


    # --------------------------------------------------------
    # EMA update
    # --------------------------------------------------------

    print(
        "\nApplying EMA teacher update..."
    )


    teacher_delta_before = snapshot(
        teacher
    )


    ema_result = ema_update(
        teacher,
        student
    )


    teacher_after = snapshot(
        teacher
    )


    teacher_delta = parameter_distance(
        teacher_delta_before,
        teacher_after
    )


    print(
        "\nTeacher update:"
    )
    print(ema_result)


    print(
        "\nTeacher parameter change:"
    )
    print(teacher_delta)


    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    passed = (
        ema_result["changed_tensors"] > 0
        and
        student_delta["total_absolute_distance"] > 0
        and
        teacher_delta["total_absolute_distance"] > 0
    )


    result = {

        "experiment":
        "EXP-030B Stage 1",

        "source_checkpoint":
        SOURCE_CHECKPOINT,

        "source_sha256":
        source_hash,

        "ema_alpha":
        EMA_ALPHA,

        "student_update":
        student_delta,

        "teacher_update":
        ema_result,

        "teacher_parameter_change":
        teacher_delta,

        "verification_passed":
        passed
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
        "\n# RESULT"
    )

    print(
        "Verification passed:",
        passed
    )


    print(
        "\nSaved:"
    )

    print(
        OUTPUT_JSON
    )


if __name__ == "__main__":

    main()