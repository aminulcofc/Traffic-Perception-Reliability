from pathlib import Path
import hashlib

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox


# ============================================================
# EXP-025
# Reliability Feature Consistency TTA
# Neck + cv3 Adaptation
#
# Current stage:
# Single-image adaptation verification completed
#
# Validates:
# - frozen teacher
# - reliable pseudo target generation
# - Neck + cv3 gradient flow
# - parameter update boundary
# ============================================================


SOURCE_CKPT = (
    r"experiments\EXP-001_YOLO11s_D0_ClearDay_Train"
    r"\weights\best.pt"
)

EXP_NAME = (
    "EXP-025_YOLO11s_D4_"
    "ReliabilityFeatureConsistency_NeckCV3"
)

# ============================================================
# FROZEN RELIABILITY SELECTION
#
# Same D4 selection used by EXP-022
# No target labels
# ============================================================

MANIFEST = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\selection\D4_p25_selected.txt"
)

TAU_R = 0.7732236981391907
TOPK = 25

EXPECTED_SELECTED_SHA256 = (
    "DD79C1F31D151248F485670F68E52462D46E3610D3185D321AEC2AC65E9AC63E"
)

EXPECTED_SELECTED_IMAGES = 1396

# ============================================================
# PREPROCESSING
# ============================================================

DEVICE = torch.device("cuda:0")

letterbox = LetterBox(
    new_shape=(640, 640),
    auto=False,
    scale_fill=False,
    scaleup=True,
    stride=32
)


def load_tensor(path):

    im = cv2.imread(
        str(path)
    )

    if im is None:
        raise RuntimeError(
            f"Could not read image: {path}"
        )

    im = letterbox(
        image=im
    )

    im = im[:, :, ::-1].transpose(
        2, 0, 1
    )

    im = np.ascontiguousarray(
        im
    )

    x = (
        torch.from_numpy(im)
        .float()
        .to(DEVICE)
        / 255.0
    )

    return x.unsqueeze(0)


print("=== EXP-025 INITIALIZATION ===")

# ============================================================
# FROZEN SELECTION AUDIT
# ============================================================

def sha256(path):

    h = hashlib.sha256()

    h.update(
        path.read_bytes()
    )

    return h.hexdigest().upper()


print()
print("=== FROZEN SELECTION AUDIT ===")


if not MANIFEST.exists():

    raise FileNotFoundError(
        "Selection manifest not found."
    )


manifest_hash = sha256(MANIFEST)


print(
    "Manifest SHA256:",
    manifest_hash
)


if manifest_hash != EXPECTED_SELECTED_SHA256:

    raise RuntimeError(
        "Frozen selection hash mismatch."
    )


selected_images = [
    line.strip()
    for line in MANIFEST.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]


print(
    "Selected images:",
    len(selected_images)
)


if len(selected_images) != EXPECTED_SELECTED_IMAGES:

    raise RuntimeError(
        "Unexpected selected image count."
    )


print(
    "Frozen selection verified."
)

# ============================================================
# FROZEN TEACHER
# ============================================================

teacher = YOLO(SOURCE_CKPT).model.to(
    DEVICE
)

teacher.eval()

for p in teacher.parameters():
    p.requires_grad_(False)


print("Teacher loaded and frozen")


# ============================================================
# TRAINABLE STUDENT
# ============================================================

student = YOLO(SOURCE_CKPT).model.to(
    DEVICE
)

print("Student loaded from source checkpoint")


# Freeze everything first

for p in student.parameters():
    p.requires_grad_(False)


# YOLO11s structure:
# model.22 = Neck
# model.23 = Detect head

neck = student.model[22]
head = student.model[23]


# Enable Neck adaptation

for p in neck.parameters():
    p.requires_grad_(True)


# Enable classification branch adaptation

for p in head.cv3.parameters():
    p.requires_grad_(True)


# Student stays in eval mode
# BN running statistics remain frozen

student.eval()


# ============================================================
# FEATURE HOOKS
# ============================================================

teacher_features = {}
student_features = {}


def teacher_hook(module, inputs, output):
    teacher_features["neck"] = output


def student_hook(module, inputs, output):
    student_features["neck"] = output


teacher_hook_handle = (
    teacher.model[22]
    .register_forward_hook(teacher_hook)
)


student_hook_handle = (
    student.model[22]
    .register_forward_hook(student_hook)
)


student_cv3_features = {}


def student_cv3_hook(module, inputs, output):
    student_cv3_features["cv3"] = output


student_cv3_hook_handles = []

for i, cv3_branch in enumerate(student.model[23].cv3):
    handle = cv3_branch.register_forward_hook(
        lambda module, inputs, output, idx=i:
            student_cv3_features.__setitem__(
                f"cv3_{idx}",
                output
            )
    )
    student_cv3_hook_handles.append(handle)



print("Neck feature hooks registered")


# ============================================================
# TRAINABLE PARAMETER AUDIT
# ============================================================

trainable_names = [
    name
    for name, p in student.named_parameters()
    if p.requires_grad
]


trainable_count = sum(
    p.numel()
    for p in student.parameters()
    if p.requires_grad
)


print()
print("=== TRAINABLE PARAMETER AUDIT ===")

print(
    "Trainable parameters:",
    trainable_count
)

print(
    "Trainable tensors:",
    len(trainable_names)
)


expected = 1692428


if trainable_count != expected:
    raise RuntimeError(
        "Unexpected trainable parameter count: "
        f"{trainable_count}"
    )


unexpected = [
    name
    for name in trainable_names
    if (
        "model.22" not in name
        and "model.23.cv3" not in name
    )
]


print(
    "Unexpected trainable tensors:",
    len(unexpected)
)


if unexpected:
    for name in unexpected:
        print(name)

    raise RuntimeError(
        "Unexpected trainable parameters detected."
    )


print()
print("=== INITIALIZATION COMPLETE ===")


# ============================================================
# BN SAFETY AUDIT
# ============================================================


def check_bn(model, name):

    bn_modules = [
        m
        for m in model.modules()
        if isinstance(
            m,
            torch.nn.modules.batchnorm._BatchNorm
        )
    ]

    bn_training = sum(
        int(m.training)
        for m in bn_modules
    )

    print()
    print(f"=== {name} BN SAFETY AUDIT ===")

    print(
        "BN modules:",
        len(bn_modules)
    )

    print(
        "BN modules in training mode:",
        bn_training
    )

    if bn_training != 0:
        raise RuntimeError(
            f"{name} BN safety violation."
        )


check_bn(
    teacher,
    "TEACHER"
)


check_bn(
    student,
    "STUDENT"
)


# ============================================================
# FEATURE CONSISTENCY HOOKS
# ============================================================

# Hooks remain active for adaptation stage.
# They will be removed after adaptation implementation.

print()
print("=== EXP-025 INITIALIZATION CHECK COMPLETE ===")

# ============================================================
# OPTIMIZER
# ============================================================

trainable_params = [
    p
    for p in student.parameters()
    if p.requires_grad
]

LR = 0.01
MOMENTUM = 0.0
WEIGHT_DECAY = 0.0
GRAD_CLIP = 10.0
LAMBDA_FEATURE = 0.1

optimizer = torch.optim.SGD(
    trainable_params,
    lr=LR,
    momentum=MOMENTUM,
    weight_decay=WEIGHT_DECAY
)

print()
print("=== OPTIMIZER INITIALIZED ===")

print(
    "Optimizer:",
    type(optimizer).__name__
)

print(
    "Learning rate:",
    LR
)

print(
    "Trainable parameter groups:",
    len(optimizer.param_groups)
)

# ============================================================
# PARAMETER SNAPSHOT TEST
# ============================================================

def parameter_snapshot(model):

    return {
        name: p.detach().clone()
        for name, p in model.named_parameters()
    }


def changed_parameters(
    before,
    after,
    atol=1e-12
):

    changed = []

    for name in before:

        difference = torch.max(
            torch.abs(
                before[name]
                -
                after[name]
            )
        ).item()

        if difference > atol:
            changed.append(name)

    return changed

# ============================================================
# TEMPORARY FEATURE FORWARD TEST
# ============================================================

print()
print("=== FEATURE FORWARD TEST ===")

x = torch.zeros(
    1,
    3,
    640,
    640,
    device=DEVICE
)

with torch.no_grad():

    teacher(x)

    student(x)


print(
    "Teacher Neck Feature:",
    teacher_features["neck"].shape
)

print(
    "Student Neck Feature:",
    student_features["neck"].shape
)


feature_loss = torch.nn.functional.mse_loss(
    student_features["neck"],
    teacher_features["neck"]
)


print(
    "Feature loss:",
    feature_loss.item()
)


print("=== FEATURE TEST COMPLETE ===")

# ============================================================
# TEMPORARY FEATURE GRADIENT TEST
# ============================================================

print()
print("=== FEATURE GRADIENT TEST ===")


student.zero_grad(
    set_to_none=True
)


x = torch.zeros(
    1,
    3,
    640,
    640,
    device=DEVICE
)


# Teacher forward
with torch.no_grad():
    teacher(x)


# Student forward with gradient
student(x)


feature_loss = torch.nn.functional.mse_loss(
    student_features["neck"],
    teacher_features["neck"].detach()
)


print(
    "Feature loss:",
    feature_loss.item()
)


feature_loss.backward()


neck_grad = sum(
    p.grad is not None
    for p in student.model[22].parameters()
)


cv3_grad = sum(
    p.grad is not None
    for p in student.model[23].cv3.parameters()
)


teacher_grad = sum(
    p.grad is not None
    for p in teacher.parameters()
)


print(
    "Neck tensors with gradients:",
    neck_grad
)

print(
    "cv3 tensors with gradients:",
    cv3_grad
)

print(
    "Teacher tensors with gradients:",
    teacher_grad
)


print("=== GRADIENT TEST COMPLETE ===")

student.zero_grad(
    set_to_none=True
)

# ============================================================
# IMAGE LOADER TEST
# ============================================================

print()
print("=== IMAGE LOADER TEST ===")

test_path = Path(
    selected_images[0]
)

test_tensor = load_tensor(
    test_path
)

print(
    "Image:",
    test_path
)

print(
    "Tensor shape:",
    test_tensor.shape
)

print(
    "Tensor range:",
    float(test_tensor.min()),
    float(test_tensor.max())
)

print(
    "=== IMAGE LOADER TEST COMPLETE ==="
)

# ============================================================
# TEMPORARY TEACHER PSEUDO TARGET TEST
# ============================================================

print()
print("=== TEACHER PSEUDO TARGET TEST ===")


test_path = Path(
    selected_images[0]
)

clean_x = load_tensor(
    test_path
)


with torch.no_grad():

    _, clean_raw = teacher(
        clean_x
    )

    clean_probs = torch.sigmoid(
        clean_raw["scores"]
    )


clean_conf, _ = clean_probs.max(
    dim=1
)


top_conf, top_idx = torch.topk(
    clean_conf,
    k=TOPK,
    dim=1
)


reliability = (
    top_conf.mean()
    .item()
)


print(
    "Test image:",
    test_path
)

print(
    "Scores shape:",
    clean_raw["scores"].shape
)

print(
    "Probability shape:",
    clean_probs.shape
)

print(
    "Top confidence shape:",
    top_conf.shape
)

print(
    "Top index shape:",
    top_idx.shape
)

print(
    "Reliability:",
    reliability
)


if reliability < TAU_R:

    raise RuntimeError(
        "Reliability gate failed."
    )


print(
    "Reliability gate passed."
)

print(
    "=== PSEUDO TARGET TEST COMPLETE ==="
)


# ============================================================
# TEMPORARY STUDENT PSEUDO LOSS TEST
# ============================================================

print()
print("=== STUDENT PSEUDO LOSS TEST ===")


student.zero_grad(
    set_to_none=True
)


# ------------------------------------------------------------
# Teacher target generation
# ------------------------------------------------------------

with torch.no_grad():

    _, teacher_raw = teacher(
        clean_x
    )

    teacher_probs = torch.sigmoid(
        teacher_raw["scores"]
    )


teacher_conf, teacher_idx = torch.max(
    teacher_probs,
    dim=1
)


top_conf, top_idx = torch.topk(
    teacher_conf,
    k=TOPK,
    dim=1
)


gather_idx = (
    top_idx.unsqueeze(1)
    .expand(
        -1,
        teacher_probs.shape[1],
        -1
    )
)


pseudo_target = torch.gather(
    teacher_probs,
    dim=2,
    index=gather_idx
).detach()


# ------------------------------------------------------------
# Student prediction
# ------------------------------------------------------------

_, student_raw = student(
    clean_x
)


student_scores = student_raw["scores"]


student_selected = torch.gather(
    student_scores,
    dim=2,
    index=gather_idx
)


# ------------------------------------------------------------
# Classification consistency loss
# ------------------------------------------------------------

cls_loss = F.binary_cross_entropy_with_logits(
    student_selected,
    pseudo_target
)


print(
    "Teacher target shape:",
    pseudo_target.shape
)

print(
    "Student logits shape:",
    student_selected.shape
)

print(
    "Classification loss:",
    cls_loss.item()
)


# ------------------------------------------------------------
# Gradient verification
# ------------------------------------------------------------

cls_loss.backward()


neck_grad = sum(
    p.grad is not None
    for p in student.model[22].parameters()
)


cv3_grad = sum(
    p.grad is not None
    for p in student.model[23].cv3.parameters()
)


teacher_grad = sum(
    p.grad is not None
    for p in teacher.parameters()
)


print(
    "Neck tensors with gradients:",
    neck_grad
)

print(
    "cv3 tensors with gradients:",
    cv3_grad
)

print(
    "Teacher tensors with gradients:",
    teacher_grad
)


print(
    "=== STUDENT PSEUDO LOSS TEST COMPLETE ==="
)


student.zero_grad(
    set_to_none=True
)

# ============================================================
# SINGLE IMAGE OPTIMIZATION UPDATE TEST
# ============================================================

print()
print("=== SINGLE IMAGE UPDATE TEST ===")


before_update = parameter_snapshot(
    student
)


student.zero_grad(
    set_to_none=True
)


# ------------------------------------------------------------
# Fresh teacher pseudo target
# ------------------------------------------------------------

with torch.no_grad():

    _, teacher_raw_update = teacher(
        clean_x
    )

    teacher_probs_update = torch.sigmoid(
        teacher_raw_update["scores"]
    )


teacher_conf_update, _ = torch.max(
    teacher_probs_update,
    dim=1
)


_, top_idx_update = torch.topk(
    teacher_conf_update,
    k=TOPK,
    dim=1
)


gather_idx_update = (
    top_idx_update.unsqueeze(1)
    .expand(
        -1,
        teacher_probs_update.shape[1],
        -1
    )
)


pseudo_target_update = torch.gather(
    teacher_probs_update,
    dim=2,
    index=gather_idx_update
).detach()



# ------------------------------------------------------------
# Fresh student forward
# ------------------------------------------------------------

# Clear old hook feature
student_features.clear()
teacher_features.clear()
student_cv3_features.clear()

# Fresh teacher feature
with torch.no_grad():
    teacher(clean_x)


# Fresh student forward
# ------------------------------------------------------------
# Student adaptation view
# ------------------------------------------------------------

adapt_x = torch.clamp(
    clean_x * 0.90,
    0.0,
    1.0
)

student_output_update = student(
    adapt_x
)
# Get cv3 raw classification feature
print(
    "Available cv3 features:",
    student_cv3_features.keys()
)

# ------------------------------------------------------------
# Use decoded detection scores for pseudo-label consistency
# cv3 is only an internal feature branch
# ------------------------------------------------------------

student_raw_update = student_output_update[1]

student_scores_update = (
    student_raw_update["scores"]
)

student_selected_update = torch.gather(
    student_scores_update,
    dim=2,
    index=gather_idx_update
)

print(
    "cv3 output shape:",
    student_cv3_features["cv3_0"].shape
)

print(
    "cv3 output shape:",
    student_selected_update.shape
)

print(
    "cv3 requires_grad:",
    student_selected_update.requires_grad
)

print(
    "cv3 grad_fn:",
    student_selected_update.grad_fn
)

# ------------------------------------------------------------
# Loss
# ------------------------------------------------------------

cls_loss_update = F.binary_cross_entropy_with_logits(
    student_selected_update,
    pseudo_target_update
)


feature_loss_update = F.mse_loss(
    student_features["neck"],
    teacher_features["neck"].detach()
)


total_loss_update = (
    cls_loss_update
    +
    LAMBDA_FEATURE * feature_loss_update
)


print(
    "Classification loss:",
    cls_loss_update.item()
)

print(
    "Feature loss:",
    feature_loss_update.item()
)

print(
    "Total loss:",
    total_loss_update.item()
)

print(
    "student_selected_update requires_grad:",
    student_selected_update.requires_grad
)

print(
    "student_selected_update grad_fn:",
    student_selected_update.grad_fn
)

print()
print("=== PRE-BACKWARD FEATURE CHECK ===")

print(
    "student neck requires_grad:",
    student_features["neck"].requires_grad
)

print(
    "student neck grad_fn:",
    student_features["neck"].grad_fn
)

print(
    "teacher neck requires_grad:",
    teacher_features["neck"].requires_grad
)

print(
    "feature loss requires_grad:",
    feature_loss_update.requires_grad
)

print(
    "feature loss grad_fn:",
    feature_loss_update.grad_fn
)

print("=== END FEATURE CHECK ===")

# ------------------------------------------------------------
# Backpropagation
# ------------------------------------------------------------

total_loss_update.backward()


print()
print("=== UPDATE GRADIENT AUDIT ===")

neck_grad_norm = 0.0
cv3_grad_norm = 0.0


for p in student.model[22].parameters():
    if p.grad is not None:
        neck_grad_norm += p.grad.abs().max().item()


for p in student.model[23].cv3.parameters():
    if p.grad is not None:
        cv3_grad_norm += p.grad.abs().max().item()


print(
    "Neck gradient magnitude:",
    neck_grad_norm
)

print(
    "cv3 gradient magnitude:",
    cv3_grad_norm
)


optimizer.step()


after_update = parameter_snapshot(
    student
)

print()

print("=== PARAMETER DELTA AUDIT ===")

for name in before_update:

    delta = torch.max(
        torch.abs(
            before_update[name]
            -
            after_update[name]
        )
    ).item()

    if delta > 1e-12:

        print(
            name,
            "delta=",
            delta
        )

print("=== PARAMETER DELTA AUDIT COMPLETE ===")

changed = changed_parameters(
    before_update,
    after_update
)


neck_changed = [
x for x in changed
if "model.22" in x
]


cv3_changed = [
x for x in changed
if "model.23.cv3" in x
]


forbidden_changed = [
x
for x in changed
if (
    "model.22" not in x
    and
    "model.23.cv3" not in x
)
]


print(
    "Changed tensors:",
    len(changed)
)

print(
    "Neck changed:",
    len(neck_changed)
)

print(
    "cv3 changed:",
    len(cv3_changed)
)

print(
    "Forbidden changed:",
    len(forbidden_changed)
)


if forbidden_changed:
    print(forbidden_changed[:10])
    raise RuntimeError(
        "Frozen parameter violation."
    )


if len(neck_changed)==0:
    raise RuntimeError(
        "Neck did not update."
    )


if len(cv3_changed)==0:
    raise RuntimeError(
        "cv3 did not update."
    )


print(
    "=== SINGLE IMAGE UPDATE TEST COMPLETE ==="
)