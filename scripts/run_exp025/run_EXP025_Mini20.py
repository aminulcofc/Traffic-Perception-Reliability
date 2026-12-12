from pathlib import Path
import hashlib
import csv
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox


# ============================================================
# EXP-025 Reliability Feature Consistency TTA
#
# Reliability Feature Consistency TTA
# Neck + cv3 Adaptation
#
# Stage:
# Full D4 adaptation
#
# ============================================================


SOURCE_CKPT = (
    r"experiments\EXP-001_YOLO11s_D0_ClearDay_Train"
    r"\weights\best.pt"
)

MANIFEST = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\selection\D4_p25_selected.txt"
)


OUTPUT_DIR = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-025_YOLO11s_D4_ReliabilityFeatureConsistency_NeckCV3"
)


CHECKPOINT_OUT = (
    OUTPUT_DIR /
    "EXP-025_ReliabilityFeatureConsistency_NeckCV3_fp32.pt"
)


LOG_OUT = (
    OUTPUT_DIR /
    "adaptation_log.csv"
)


DEVICE = torch.device("cuda:0")


SEED = 42


# frozen reliability
TAU_R = 0.7732236981391907

TOPK = 25


EXPECTED_MANIFEST_SHA256 = (
    "DD79C1F31D151248F485670F68E52462D46E3610D3185D321AEC2AC65E9AC63E"
)


ADAPTATION_IMAGES = None

LR = 0.01

LAMBDA_FEATURE = 0.1


# ============================================================
# Reproducibility
# ============================================================


torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)



# ============================================================
# Helpers
# ============================================================


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest().upper()



def load_tensor(path):

    im = cv2.imread(str(path))

    if im is None:
        raise RuntimeError(
            f"Cannot read image {path}"
        )


    im = letterbox(
        image=im
    )


    im = im[:, :, ::-1].transpose(
        2,
        0,
        1
    )


    im = np.ascontiguousarray(im)


    x = (
        torch.from_numpy(im)
        .float()
        .to(DEVICE)
        /
        255.0
    )


    return x.unsqueeze(0)



def snapshot(model):

    return {
        n:p.detach().clone()
        for n,p in model.named_parameters()
    }



def changed(before, after):

    result=[]

    for n in before:

        delta = torch.max(
            torch.abs(
                before[n]-after[n]
            )
        ).item()

        if delta > 0:
            result.append(n)

    return result



# ============================================================
# Preprocessing
# ============================================================


letterbox = LetterBox(
    new_shape=(640,640),
    auto=False,
    scale_fill=False,
    scaleup=True,
    stride=32
)



print("=== EXP-025 FULL ADAPTATION START ===")


# ============================================================
# Manifest check
# ============================================================


if sha256(MANIFEST) != EXPECTED_MANIFEST_SHA256:

    raise RuntimeError(
        "Manifest hash mismatch"
    )


selected_images = [
    x.strip()
    for x in MANIFEST.read_text(
        encoding="utf-8"
    ).splitlines()
    if x.strip()
]


adaptation_images = selected_images

print(
    "Adaptation images:",
    len(adaptation_images)
)


# ============================================================
# Teacher
# ============================================================


teacher = YOLO(
    SOURCE_CKPT
).model.to(
    DEVICE
)


teacher.eval()


for p in teacher.parameters():

    p.requires_grad_(False)



print(
    "Teacher ready"
)



# ============================================================
# Student
# ============================================================


student = YOLO(
    SOURCE_CKPT
).model.to(
    DEVICE
)


for p in student.parameters():

    p.requires_grad_(False)



neck = student.model[22]

head = student.model[23]


for p in neck.parameters():

    p.requires_grad_(True)



for p in head.cv3.parameters():

    p.requires_grad_(True)



# ------------------------------------------------------------
# Student train mode for gradient flow
# BN statistics remain frozen
# ------------------------------------------------------------

student.train()

for m in student.modules():
    if isinstance(
        m,
        torch.nn.modules.batchnorm._BatchNorm
    ):
        m.eval()


print(
    "Student ready"
)


# ============================================================
# Feature hooks
# ============================================================


teacher_features={}
student_features={}



def teacher_hook(
    module,
    inp,
    out
):

    teacher_features["neck"]=out



def student_hook(
    module,
    inp,
    out
):

    student_features["neck"]=out



teacher.model[22].register_forward_hook(
    teacher_hook
)


student.model[22].register_forward_hook(
    student_hook
)

student_cv3_features = {}


def student_cv3_hook_0(
    module,
    inp,
    out
):
    student_cv3_features["cv3_0"] = out


def student_cv3_hook_1(
    module,
    inp,
    out
):
    student_cv3_features["cv3_1"] = out


def student_cv3_hook_2(
    module,
    inp,
    out
):
    student_cv3_features["cv3_2"] = out



head.cv3[0].register_forward_hook(
    student_cv3_hook_0
)

head.cv3[1].register_forward_hook(
    student_cv3_hook_1
)

head.cv3[2].register_forward_hook(
    student_cv3_hook_2
)

# ============================================================
# Optimizer
# ============================================================


optimizer=torch.optim.SGD(
    [
        p
        for p in student.parameters()
        if p.requires_grad
    ],
    lr=LR
)



print(
    "Optimizer ready"
)



# ============================================================
# Parameter audit
# ============================================================


trainable=sum(
    p.numel()
    for p in student.parameters()
    if p.requires_grad
)


print(
    "Trainable parameters:",
    trainable
)


if trainable != 1692428:

    raise RuntimeError(
        "Unexpected trainable parameter count"
    )

# ============================================================
# EXP-025 FULL D4 ADAPTATION LOOP
# ============================================================


print()
print("=== STARTING FULL D4 ADAPTATION ===")

if OUTPUT_DIR.exists():
    raise RuntimeError(
        f"Output already exists: {OUTPUT_DIR}"
    )


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)


teacher.eval()

student.train()

for m in student.modules():
    if isinstance(
        m,
        torch.nn.modules.batchnorm._BatchNorm
    ):
        m.eval()



before_update = snapshot(student)



log_file = open(
    LOG_OUT,
    "w",
    newline=""
)

writer = csv.writer(log_file)


writer.writerow(
    [
        "index",
        "image",
        "reliability",
        "cls_loss",
        "feature_loss",
        "total_loss"
    ]
)



start_time = time.time()



for idx, image_path in enumerate(
    adaptation_images,
    start=1
):


    print()
    print(
        f"[{idx}/{len(adaptation_images)}]",
        image_path
    )


    clean = load_tensor(
        image_path
    )


    # --------------------------------------------------------
    # Teacher pseudo target
    # --------------------------------------------------------

    with torch.no_grad():


        _, teacher_raw = teacher(
            clean
        )


        teacher_scores = (
            torch.sigmoid(
                teacher_raw["scores"]
            )
        )


        confidence, indices = (
            teacher_scores.max(
                dim=1
            )
        )


        top_conf, top_idx = torch.topk(
            confidence,
            k=TOPK,
            dim=1
        )


        reliability = (
            top_conf.mean()
            .item()
        )


        if reliability < TAU_R:

            raise RuntimeError(
                "Reliability gate failed"
            )


        gather_idx = (
            top_idx
            .unsqueeze(1)
            .expand(
                -1,
                teacher_scores.shape[1],
                -1
            )
        )


        target = torch.gather(
            teacher_scores,
            dim=2,
            index=gather_idx
        ).detach()



    # --------------------------------------------------------
    # Student forward
    # --------------------------------------------------------

    optimizer.zero_grad(
        set_to_none=True
    )


    student_raw = student(
        clean
    )

    print(
        "Student raw type:",
        type(student_raw)
    )

    print(
        "Student raw keys:",
        student_raw.keys()
    )

    # --------------------------------------------------------
    # CV3 classification feature loss
    # --------------------------------------------------------

    cv3_outputs = [
        student_cv3_features["cv3_0"],
        student_cv3_features["cv3_1"],
        student_cv3_features["cv3_2"]
    ]


    # classification branch output
    student_cls_maps = []

    for x in cv3_outputs:
        student_cls_maps.append(
            x.mean(dim=(2,3))
        )


    student_cls_logits = torch.stack(
        student_cls_maps,
        dim=0
    ).mean(dim=0)


    # match teacher target dimension
    student_cls_logits = student_cls_logits.unsqueeze(-1).expand(
        -1,
        -1,
        TOPK
    )


    target_cls = target.mean(dim=2, keepdim=True).expand_as(
        student_cls_logits
    )


    cls_loss = F.binary_cross_entropy_with_logits(
        student_cls_logits,
        target_cls
    )

    # --------------------------------------------------------
    # Feature consistency
    # --------------------------------------------------------

    feature_loss = F.mse_loss(
        student_features["neck"],
        teacher_features["neck"].detach()
    )


    total_loss = (
        cls_loss
        +
        LAMBDA_FEATURE
        *
        feature_loss
    )

    print(
        "Loss grad check:",
        total_loss.requires_grad,
        total_loss.grad_fn
    )

    total_loss.backward()


    # ========================================================
    # DEBUG GRADIENT AUDIT
    # ========================================================

    neck_grad = sum(
        p.grad.abs().sum().item()
        for p in student.model[22].parameters()
        if p.grad is not None
    )

    cv3_grad = sum(
        p.grad.abs().sum().item()
        for p in student.model[23].cv3.parameters()
        if p.grad is not None
    )

    print(
        "Gradient audit:",
        "neck=",
        neck_grad,
        "cv3=",
        cv3_grad
    )


    optimizer.step()



    print(
        "cls_loss:",
        float(cls_loss),
        "feature_loss:",
        float(feature_loss),
        "total:",
        float(total_loss)
    )



    writer.writerow(
        [
            idx,
            str(image_path),
            reliability,
            float(cls_loss),
            float(feature_loss),
            float(total_loss)
        ]
    )



log_file.close()



# ============================================================
# PARAMETER DELTA AUDIT
# ============================================================


after_update = snapshot(student)



changed_params = changed(
    before_update,
    after_update
)



neck_changed = [
    x
    for x in changed_params
    if "model.22" in x
]


cv3_changed = [
    x
    for x in changed_params
    if "model.23.cv3" in x
]


forbidden_changed = [
    x
    for x in changed_params
    if (
        "model.22" not in x
        and
        "model.23.cv3" not in x
    )
]



print()
print("=== FINAL UPDATE AUDIT ===")


print(
    "Changed:",
    len(changed_params)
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



if len(neck_changed)==0:

    raise RuntimeError(
        "Neck did not update"
    )



if len(cv3_changed)==0:

    raise RuntimeError(
        "cv3 did not update"
    )



if len(forbidden_changed)!=0:

    raise RuntimeError(
        "Forbidden parameters changed"
    )



# ============================================================
# SAVE CHECKPOINT
# ============================================================


wrapper = YOLO(
    SOURCE_CKPT
)


wrapper.model = student


wrapper.save(
    str(CHECKPOINT_OUT)
)



elapsed = (
    time.time()
    -
    start_time
)



print()
print("=== EXP-025 FULL D4 COMPLETE ===")

print(
    "Checkpoint:",
    CHECKPOINT_OUT
)


print(
    "Elapsed seconds:",
    elapsed
)