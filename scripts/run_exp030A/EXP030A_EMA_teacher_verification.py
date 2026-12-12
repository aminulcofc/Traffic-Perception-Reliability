from pathlib import Path
import hashlib
import copy
import json
import torch
from ultralytics import YOLO


# ============================================================
# EXP-030A EMA Teacher Verification
#
# Purpose:
# Verify:
# - source checkpoint integrity
# - teacher initialization
# - student initialization
# - student update
# - EMA teacher update
# - update magnitude relationship
#
# No dataset
# No CTTA loop
# No evaluation
# ============================================================


SOURCE_CKPT = Path(
    r"experiments\EXP-001_YOLO11s_D0_ClearDay_Train\weights\best.pt"
)


OUTPUT_DIR = Path(
    r"experiments\milestone_3A_ctta\development\EXP-030A_EMA_Teacher_Verification"
)


OUTPUT_FILE = OUTPUT_DIR / "EXP030A_EMA_teacher_verification.json"


ALPHA = 0.999


DEVICE = "cuda:0"


# ============================================================
# Utility
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def snapshot(model):

    return {
        k: v.detach().clone().cpu()
        for k, v in model.state_dict().items()
    }


def parameter_delta(before, after):

    changed = 0
    total = 0.0
    maximum = 0.0

    for k in before:

        delta = torch.abs(
            before[k] - after[k]
        ).max().item()

        if delta > 0:

            changed += 1
            total += torch.abs(
                before[k] - after[k]
            ).sum().item()

            maximum = max(
                maximum,
                delta
            )

    return {
        "changed_tensors": changed,
        "total_absolute_delta": total,
        "maximum_tensor_delta": maximum
    }

def model_distance(model_a, model_b):

    total = 0.0
    maximum = 0.0

    state_a = model_a.state_dict()
    state_b = model_b.state_dict()

    for k in state_a:

        if not torch.is_floating_point(state_a[k]):
            continue

        diff = torch.abs(
            state_a[k].detach()
            -
            state_b[k].detach()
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


def ema_update(student, teacher, alpha):

    with torch.no_grad():

        student_state = student.state_dict()
        teacher_state = teacher.state_dict()

        for key in teacher_state:

            if torch.is_floating_point(
                teacher_state[key]
            ):

                teacher_state[key].mul_(alpha).add_(
                    student_state[key],
                    alpha=1-alpha
                )

            else:
                teacher_state[key].copy_(
                    student_state[key]
                )

        teacher.load_state_dict(
            teacher_state
        )


# ============================================================
# Main
# ============================================================

def main():

    print("EXP-030A EMA TEACHER VERIFICATION")
    print("=" * 40)


    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    if not SOURCE_CKPT.exists():

        raise FileNotFoundError(
            SOURCE_CKPT
        )


    source_hash_before = sha256(
        SOURCE_CKPT
    )


    print()
    print("Source checkpoint:")
    print(SOURCE_CKPT)

    print()
    print("SHA256:")
    print(source_hash_before)


    print()
    print("Loading source model...")


    source = YOLO(
        str(SOURCE_CKPT)
    )


    student = copy.deepcopy(
        source.model
    )

    teacher = copy.deepcopy(
        source.model
    )


    student.to(DEVICE)
    teacher.to(DEVICE)


    print("Teacher initialized")
    print("Student initialized")


    teacher_initial = snapshot(
        teacher
    )

    student_initial = snapshot(
        student
    )


    # --------------------------------------------------------
    # Controlled student update
    # --------------------------------------------------------

    print()
    print("Running controlled student update...")


    optimizer = torch.optim.SGD(
        student.parameters(),
        lr=1e-5
    )


    dummy_loss = None


    for p in student.parameters():

        p.requires_grad_(True)

        dummy_loss = (
            p.mean()
            if dummy_loss is None
            else dummy_loss + p.mean()
        )


    optimizer.zero_grad()

    dummy_loss.backward()

    optimizer.step()


    student_after = snapshot(
        student
    )

    student_reference = copy.deepcopy(student)


    student_delta = parameter_delta(
        student_initial,
        student_after
    )


    print()
    print("Student update:")
    print(student_delta)

    distance_before_ema = model_distance(
        student_reference,
        teacher
    )

    print()
    print("Distance before EMA:")
    print(distance_before_ema)


    # --------------------------------------------------------
    # EMA update
    # --------------------------------------------------------

    print()
    print("Applying EMA update...")


    ema_update(
        student,
        teacher,
        ALPHA
    )


    teacher_after = snapshot(
        teacher
    )


    teacher_delta = parameter_delta(
        teacher_initial,
        teacher_after
    )


    print()
    print("Teacher update:")
    print(teacher_delta)


    distance_after_ema = model_distance(
        student_reference,
        teacher
    )

    print()
    print("Distance after EMA:")
    print(distance_after_ema)

    # --------------------------------------------------------
    # Verification
    # --------------------------------------------------------

    passed = True


    if student_delta["changed_tensors"] == 0:
        passed = False


    if teacher_delta["changed_tensors"] == 0:
        passed = False


    ema_error = 0.0
    max_error = 0.0

    teacher_old = teacher_initial
    teacher_new = snapshot(teacher)
    student_state = student_reference.state_dict()

    for k in teacher_old:

        if not torch.is_floating_point(
            teacher_old[k]
        ):
            continue

        expected = (
            ALPHA * teacher_old[k]
            +
            (1 - ALPHA) * student_state[k].cpu()
        )

        diff = torch.abs(
            expected - teacher_new[k].cpu()
        )

        ema_error += diff.sum().item()

        max_error = max(
            max_error,
            diff.max().item()
        )


    if ema_error > 1e-6:
        passed = False


    source_hash_after = sha256(
        SOURCE_CKPT
    )


    if source_hash_before != source_hash_after:

        passed = False


    result = {

        "ema_error": ema_error,
        "ema_max_error": max_error,

        "experiment":
        "EXP-030A_EMA_Teacher_Verification",

        "source_checkpoint":
        str(SOURCE_CKPT),

        "source_sha256_before":
        source_hash_before,

        "source_sha256_after":
        source_hash_after,

        "ema_alpha":
        ALPHA,

        "student_delta":
        student_delta,

        "teacher_delta":
        teacher_delta,
        "distance_before_ema":
        distance_before_ema,

        "distance_after_ema":
        distance_after_ema,

        "verification_passed":
        passed
    }


    with open(
        OUTPUT_FILE,
        "w"
    ) as f:

        json.dump(
            result,
            f,
            indent=4
        )


    print()
    print("# RESULT")
    print()

    print(
        "Verification passed:",
        passed
    )

    print()
    print("Saved:")
    print(OUTPUT_FILE)



if __name__ == "__main__":

    main()