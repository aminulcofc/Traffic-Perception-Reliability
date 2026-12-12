from pathlib import Path
import csv
import hashlib
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox


# ============================================================
# EXP-017
# Reliability + photometric-uncertainty weighted
# parameter-efficient cv3 adaptation
#
# IMPORTANT:
# - still-image / offline transductive TTA
# - NOT genuine temporal CTTA
# - NO target labels
# ============================================================

EXP_ID = "EXP-017"

SOURCE = Path(
    r"experiments\EXP-001_YOLO11s_D0_ClearDay_Train\weights\best.pt"
)

MANIFEST = Path(
    r"data\manifests\D4_ClearNight_val.txt"
)

OUTPUT_DIR = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\EXP-017_YOLO11s_D4_ReliabilityUncertainty_cv3"
)

CHECKPOINT_OUT = OUTPUT_DIR / (
    "EXP-017_ReliabilityUncertainty_cv3_fp32.pt"
)

LOG_OUT = OUTPUT_DIR / "adaptation_log.csv"

SUMMARY_OUT = OUTPUT_DIR / "adaptation_summary.txt"

DEVICE = torch.device("cuda:0")

SEED = 42

# ------------------------------------------------------------
# Frozen source-derived reliability mechanism
# ------------------------------------------------------------

TAU_R = 0.7732236981391907
TOPK = 25

# ------------------------------------------------------------
# Frozen source-derived photometric uncertainty scale
#
# D0 reliability-selected set p75 disagreement
# ------------------------------------------------------------

TAU_U = 0.00043496632133610547

DARK_FACTOR = 0.90
BRIGHT_FACTOR = 1.10

EPS = 1e-12

# ------------------------------------------------------------
# Parameter-efficient optimizer
# ------------------------------------------------------------

LR = 0.1
MOMENTUM = 0.0
WEIGHT_DECAY = 0.0
GRAD_CLIP = 10.0


# ============================================================
# REPRODUCIBILITY
# ============================================================

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest().upper()


# ============================================================
# SAFETY CHECKS
# ============================================================

if not SOURCE.exists():
    raise FileNotFoundError(
        f"Missing source checkpoint: {SOURCE}"
    )

if not MANIFEST.exists():
    raise FileNotFoundError(
        f"Missing target manifest: {MANIFEST}"
    )

if OUTPUT_DIR.exists():
    raise RuntimeError(
        f"EXP-017 output already exists: {OUTPUT_DIR}\n"
        "Refusing to overwrite an experiment directory."
    )

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)


# ============================================================
# PREPROCESSING
# ============================================================

letterbox = LetterBox(
    new_shape=(640, 640),
    auto=False,
    scale_fill=False,
    scaleup=True,
    stride=32
)


def load_tensor(path):

    im = cv2.imread(str(path))

    if im is None:
        raise RuntimeError(
            f"Could not read image: {path}"
        )

    im = letterbox(image=im)

    x = im[:, :, ::-1].transpose(
        2, 0, 1
    )

    x = np.ascontiguousarray(x)

    x = (
        torch.from_numpy(x)
        .float()
        .to(DEVICE)
        / 255.0
    )

    return x.unsqueeze(0)


# ============================================================
# FIXED SOURCE TEACHER
# ============================================================

teacher_wrapper = YOLO(
    str(SOURCE)
)

teacher = teacher_wrapper.model.to(
    DEVICE
)

teacher.eval()

for p in teacher.parameters():
    p.requires_grad_(False)


# ============================================================
# STUDENT
# ============================================================

student_wrapper = YOLO(
    str(SOURCE)
)

student = student_wrapper.model.to(
    DEVICE
)

# Critical:
# eval mode freezes BN running statistics.
student.eval()

for p in student.parameters():
    p.requires_grad_(False)

head = student.model[-1]

for p in head.cv3.parameters():
    p.requires_grad_(True)

trainable = [
    p
    for p in student.parameters()
    if p.requires_grad
]

trainable_count = sum(
    p.numel()
    for p in trainable
)

if trainable_count != 181004:
    raise RuntimeError(
        "Unexpected cv3 trainable parameter count: "
        f"{trainable_count}"
    )


optimizer = torch.optim.SGD(
    trainable,
    lr=LR,
    momentum=MOMENTUM,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# TARGET STREAM
# ============================================================

paths = [
    Path(line.strip())
    for line in MANIFEST.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

total_images = len(paths)

selected_images = 0
rejected_images = 0

weight_values = []
loss_values = []
grad_values = []

start_time = time.time()


# ============================================================
# LOG FILE
# ============================================================

with open(
    LOG_OUT,
    "w",
    newline="",
    encoding="utf-8"
) as log_file:

    writer = csv.writer(
        log_file
    )

    writer.writerow([
        "index",
        "image",
        "selected",
        "raw_top25_mean",
        "photometric_disagreement",
        "uncertainty_weight",
        "loss",
        "grad_norm"
    ])


    # ========================================================
    # ADAPTATION PASS
    # ========================================================

    for index, path in enumerate(
        paths,
        start=1
    ):

        clean_x = load_tensor(
            path
        )


        # ----------------------------------------------------
        # FIXED SOURCE TEACHER
        # ----------------------------------------------------

        with torch.no_grad():

            _, clean_raw = teacher(
                clean_x
            )

            clean_probs = torch.sigmoid(
                clean_raw["scores"]
            )

            clean_conf, _ = (
                clean_probs.max(dim=1)
            )

            top_conf, top_idx = (
                torch.topk(
                    clean_conf,
                    k=TOPK,
                    dim=1
                )
            )

            reliability = (
                top_conf.mean().item()
            )


        # ----------------------------------------------------
        # HARD RELIABILITY ELIGIBILITY
        # ----------------------------------------------------

        if reliability < TAU_R:

            rejected_images += 1

            writer.writerow([
                index,
                str(path),
                0,
                reliability,
                "",
                "",
                "",
                ""
            ])

            if (
                index % 100 == 0
                or index == total_images
            ):

                print(
                    f"[{index}/{total_images}] "
                    f"selected={selected_images} "
                    f"rejected={rejected_images}"
                )

            continue


        selected_images += 1


        # ----------------------------------------------------
        # GEOMETRY-PRESERVING PHOTOMETRIC VIEWS
        # ----------------------------------------------------

        dark_x = torch.clamp(
            clean_x * DARK_FACTOR,
            0.0,
            1.0
        )

        bright_x = torch.clamp(
            clean_x * BRIGHT_FACTOR,
            0.0,
            1.0
        )


        # ----------------------------------------------------
        # TEACHER UNCERTAINTY + TARGETS
        # ----------------------------------------------------

        with torch.no_grad():

            _, dark_teacher_raw = teacher(
                dark_x
            )

            _, bright_teacher_raw = teacher(
                bright_x
            )

            dark_teacher_probs = (
                torch.sigmoid(
                    dark_teacher_raw["scores"]
                )
            )

            bright_teacher_probs = (
                torch.sigmoid(
                    bright_teacher_raw["scores"]
                )
            )


            gather_idx = (
                top_idx.unsqueeze(1)
                .expand(
                    -1,
                    clean_probs.shape[1],
                    -1
                )
            )


            teacher_target = torch.gather(
                clean_probs,
                dim=2,
                index=gather_idx
            ).detach()


            dark_teacher_selected = (
                torch.gather(
                    dark_teacher_probs,
                    dim=2,
                    index=gather_idx
                )
            )

            bright_teacher_selected = (
                torch.gather(
                    bright_teacher_probs,
                    dim=2,
                    index=gather_idx
                )
            )


            uncertainty = (
                0.5
                * (
                    (
                        dark_teacher_selected
                        - teacher_target
                    ).abs().mean()
                    +
                    (
                        bright_teacher_selected
                        - teacher_target
                    ).abs().mean()
                )
            ).item()


            uncertainty_weight = min(
                1.0,
                TAU_U
                / (
                    uncertainty
                    + EPS
                )
            )


            anchor_weights = (
                top_conf.detach()
            )

            anchor_weights = (
                anchor_weights
                / (
                    anchor_weights.mean(
                        dim=1,
                        keepdim=True
                    )
                    + EPS
                )
            )


        # ----------------------------------------------------
        # ONE PARAMETER-EFFICIENT UPDATE
        #
        # We backprop dark and bright views separately to
        # reduce peak VRAM while preserving their average loss.
        # ----------------------------------------------------

        optimizer.zero_grad(
            set_to_none=True
        )


        _, dark_student_raw = student(
            dark_x
        )

        dark_student_logits = torch.gather(
            dark_student_raw["scores"],
            dim=2,
            index=gather_idx
        )

        dark_bce = (
            F.binary_cross_entropy_with_logits(
                dark_student_logits,
                teacher_target,
                reduction="none"
            )
        )

        dark_per_anchor = (
            dark_bce.mean(dim=1)
        )

        dark_loss = (
            0.5
            * uncertainty_weight
            * (
                dark_per_anchor
                * anchor_weights
            ).mean()
        )

        dark_loss.backward()


        del dark_student_raw
        del dark_student_logits
        del dark_bce
        del dark_per_anchor


        _, bright_student_raw = student(
            bright_x
        )

        bright_student_logits = (
            torch.gather(
                bright_student_raw["scores"],
                dim=2,
                index=gather_idx
            )
        )

        bright_bce = (
            F.binary_cross_entropy_with_logits(
                bright_student_logits,
                teacher_target,
                reduction="none"
            )
        )

        bright_per_anchor = (
            bright_bce.mean(dim=1)
        )

        bright_loss = (
            0.5
            * uncertainty_weight
            * (
                bright_per_anchor
                * anchor_weights
            ).mean()
        )

        bright_loss.backward()


        total_loss = (
            dark_loss.detach()
            + bright_loss.detach()
        ).item()


        grad_norm = (
            torch.nn.utils.clip_grad_norm_(
                trainable,
                max_norm=GRAD_CLIP
            )
        )

        grad_norm_value = float(
            grad_norm
        )


        optimizer.step()


        weight_values.append(
            uncertainty_weight
        )

        loss_values.append(
            total_loss
        )

        grad_values.append(
            grad_norm_value
        )


        writer.writerow([
            index,
            str(path),
            1,
            reliability,
            uncertainty,
            uncertainty_weight,
            total_loss,
            grad_norm_value
        ])


        if (
            index % 100 == 0
            or index == total_images
        ):

            elapsed = (
                time.time()
                - start_time
            )

            print(
                f"[{index}/{total_images}] "
                f"selected={selected_images} "
                f"rejected={rejected_images} "
                f"last_w={uncertainty_weight:.6f} "
                f"last_loss={total_loss:.8f} "
                f"elapsed_s={elapsed:.1f}"
            )


# ============================================================
# FINAL SAFETY CHECK
# ============================================================

if selected_images != 1396:
    raise RuntimeError(
        "Frozen reliability-selection mismatch: "
        f"expected 1396, observed {selected_images}"
    )

if rejected_images != 1620:
    raise RuntimeError(
        "Frozen rejection-count mismatch: "
        f"expected 1620, observed {rejected_images}"
    )


# ============================================================
# SAVE STUDENT CHECKPOINT
# ============================================================

student_wrapper.model = student

student_wrapper.save(
    str(CHECKPOINT_OUT)
)


# ============================================================
# SUMMARY
# ============================================================

elapsed = (
    time.time()
    - start_time
)

weights_np = np.asarray(
    weight_values,
    dtype=np.float64
)

losses_np = np.asarray(
    loss_values,
    dtype=np.float64
)

grads_np = np.asarray(
    grad_values,
    dtype=np.float64
)


summary = f"""
EXP-017 ADAPTATION SUMMARY
==========================

Experiment:
{EXP_ID}

Method:
Reliability-gated +
photometric-uncertainty-weighted +
fixed-teacher consistency +
cv3-only parameter-efficient adaptation

Experimental scope:
offline/transductive still-image TTA
NOT genuine temporal CTTA

Source checkpoint:
{SOURCE}

Source SHA256:
{sha256(SOURCE)}

Target manifest:
{MANIFEST}

Target images:
{total_images}

Selected images:
{selected_images}

Rejected images:
{rejected_images}

Selection rate:
{100.0 * selected_images / total_images:.12f}%

Frozen reliability tau_R:
{TAU_R}

Top-k anchors:
{TOPK}

Frozen source-derived uncertainty scale tau_U:
{TAU_U}

Dark factor:
{DARK_FACTOR}

Bright factor:
{BRIGHT_FACTOR}

Soft uncertainty rule:
w = min(1, tau_U / (U + eps))

Mean uncertainty weight:
{weights_np.mean()}

Median uncertainty weight:
{np.median(weights_np)}

Minimum uncertainty weight:
{weights_np.min()}

Maximum uncertainty weight:
{weights_np.max()}

Trainable scope:
model.23.cv3 only

Trainable parameters:
{trainable_count}

Optimizer:
SGD

Learning rate:
{LR}

Momentum:
{MOMENTUM}

Weight decay:
{WEIGHT_DECAY}

Gradient clipping:
{GRAD_CLIP}

Mean adaptation loss:
{losses_np.mean()}

Median adaptation loss:
{np.median(losses_np)}

Mean pre-clipping gradient norm:
{grads_np.mean()}

Maximum pre-clipping gradient norm:
{grads_np.max()}

Runtime seconds:
{elapsed}

Ground-truth labels accessed:
NO

Target AP used for adaptation decisions:
NO

Checkpoint:
{CHECKPOINT_OUT}
""".strip()


SUMMARY_OUT.write_text(
    summary + "\n",
    encoding="utf-8"
)


print()
print(summary)

print()
print(
    "Checkpoint SHA256:",
    sha256(CHECKPOINT_OUT)
)

print(
    "Log SHA256:",
    sha256(LOG_OUT)
)

print(
    "Summary SHA256:",
    sha256(SUMMARY_OUT)
)

