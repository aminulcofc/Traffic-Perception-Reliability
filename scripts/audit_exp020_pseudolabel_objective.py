from pathlib import Path
import csv
import hashlib
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox


# ============================================================
# PURPOSE
# ============================================================
#
# Label-free diagnostic only.
#
# Compare two classification objectives on exactly the same
# frozen D4 reliability-selected images:
#
# A) EXP-017 soft fixed-teacher consistency
# B) hard teacher-derived pseudo-label classification
#
# No optimizer.
# No parameter update.
# No checkpoint save.
# No ground-truth labels.
# No AP computation.
#
# ============================================================


SOURCE = Path(
    r"experiments\EXP-001_YOLO11s_D0_ClearDay_Train"
    r"\weights\best.pt"
)

SELECTED_MANIFEST = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\selection\D4_p25_selected.txt"
)

OUTPUT_DIR = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\audits\EXP020_pseudolabel_objective_signal"
)

CSV_OUT = OUTPUT_DIR / "objective_signal_audit.csv"
SUMMARY_OUT = OUTPUT_DIR / "objective_signal_summary.txt"


EXPECTED_SOURCE_SHA256 = (
    "D870EB51EFB7815FE73F4169924134CCE5AF12BD5714F605AF519C01DD28BA4A"
)

EXPECTED_SELECTED_MANIFEST_SHA256 = (
    "DD79C1F31D151248F485670F68E52462D46E3610D3185D321AEC2AC65E9AC63E"
)


DEVICE = torch.device("cuda:0")
SEED = 42

TAU_R = 0.7732236981391907
TOPK = 25

TAU_U = 0.00043496632133610547
DARK_FACTOR = 0.90
BRIGHT_FACTOR = 1.10
EPS = 1e-12

EXPECTED_SELECTED_IMAGES = 1396
EXPECTED_TRAINABLE_PARAMS = 181004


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
# SAFETY
# ============================================================

if not SOURCE.exists():
    raise FileNotFoundError(
        f"Missing source checkpoint: {SOURCE}"
    )

if not SELECTED_MANIFEST.exists():
    raise FileNotFoundError(
        f"Missing selected manifest: {SELECTED_MANIFEST}"
    )

if sha256(SOURCE) != EXPECTED_SOURCE_SHA256:
    raise RuntimeError(
        "Unexpected source checkpoint hash."
    )

if (
    sha256(SELECTED_MANIFEST)
    != EXPECTED_SELECTED_MANIFEST_SHA256
):
    raise RuntimeError(
        "Unexpected selected-manifest hash."
    )

if OUTPUT_DIR.exists():
    raise RuntimeError(
        f"Audit output already exists: {OUTPUT_DIR}"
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
# MODELS
# ============================================================

teacher = YOLO(
    str(SOURCE)
).model.to(DEVICE)

teacher.eval()

for p in teacher.parameters():
    p.requires_grad_(False)


student = YOLO(
    str(SOURCE)
).model.to(DEVICE)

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

if trainable_count != EXPECTED_TRAINABLE_PARAMS:
    raise RuntimeError(
        "Unexpected cv3 trainable parameter count: "
        f"{trainable_count}"
    )


# ============================================================
# GRADIENT HELPERS
# ============================================================

def zero_grad():
    for p in trainable:
        p.grad = None


def gradient_vector():
    parts = []

    for p in trainable:
        if p.grad is None:
            parts.append(
                torch.zeros_like(p).reshape(-1)
            )
        else:
            parts.append(
                p.grad.detach().reshape(-1)
            )

    return torch.cat(parts)


def grad_norm(vector):
    return float(
        torch.linalg.vector_norm(vector).item()
    )


def cosine(a, b):
    na = torch.linalg.vector_norm(a)
    nb = torch.linalg.vector_norm(b)

    denom = na * nb

    if denom.item() <= 0.0:
        return float("nan")

    return float(
        torch.dot(a, b).div(denom).item()
    )


def objective_gradient(
    dark_x,
    bright_x,
    gather_idx,
    target,
    anchor_weights,
    uncertainty_weight
):
    zero_grad()

    total_loss_value = 0.0

    _, dark_raw = student(
        dark_x
    )

    dark_logits = torch.gather(
        dark_raw["scores"],
        dim=2,
        index=gather_idx
    )

    dark_bce = (
        F.binary_cross_entropy_with_logits(
            dark_logits,
            target,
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

    total_loss_value += float(
        dark_loss.detach().item()
    )

    del dark_raw
    del dark_logits
    del dark_bce
    del dark_per_anchor
    del dark_loss

    _, bright_raw = student(
        bright_x
    )

    bright_logits = torch.gather(
        bright_raw["scores"],
        dim=2,
        index=gather_idx
    )

    bright_bce = (
        F.binary_cross_entropy_with_logits(
            bright_logits,
            target,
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

    total_loss_value += float(
        bright_loss.detach().item()
    )

    del bright_raw
    del bright_logits
    del bright_bce
    del bright_per_anchor
    del bright_loss

    g = gradient_vector()

    return (
        total_loss_value,
        g
    )


# ============================================================
# INPUT STREAM
# ============================================================

paths = [
    Path(line.strip())
    for line in SELECTED_MANIFEST.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

if len(paths) != EXPECTED_SELECTED_IMAGES:
    raise RuntimeError(
        "Unexpected selected-manifest count: "
        f"{len(paths)}"
    )


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)


rows = []

soft_grad_norms = []
hard_grad_norms = []

soft_losses = []
hard_losses = []

grad_ratios = []
cosines = []

uncertainty_weights = []
reliabilities = []

pseudo_class_counts = np.zeros(
    4,
    dtype=np.int64
)


# ============================================================
# LABEL-FREE OBJECTIVE AUDIT
# ============================================================

with open(
    CSV_OUT,
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

    writer = csv.writer(
        csv_file
    )

    writer.writerow([
        "index",
        "image",
        "raw_top25_mean",
        "photometric_disagreement",
        "uncertainty_weight",
        "soft_consistency_loss",
        "soft_consistency_grad_norm",
        "hard_pseudolabel_loss",
        "hard_pseudolabel_grad_norm",
        "hard_to_soft_grad_ratio",
        "gradient_cosine"
    ])

    for index, path in enumerate(
        paths,
        start=1
    ):

        clean_x = load_tensor(
            path
        )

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

            reliability = float(
                top_conf.mean().item()
            )

            if reliability < TAU_R:
                raise RuntimeError(
                    "Frozen selected manifest contains "
                    "an image below tau_R: "
                    f"{path}"
                )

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
                top_idx
                .unsqueeze(1)
                .expand(
                    -1,
                    clean_probs.shape[1],
                    -1
                )
            )

            soft_target = torch.gather(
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

            disagreement = float(
                (
                    0.5
                    * (
                        (
                            dark_teacher_selected
                            - soft_target
                        ).abs().mean()
                        +
                        (
                            bright_teacher_selected
                            - soft_target
                        ).abs().mean()
                    )
                ).item()
            )

            uncertainty_weight = min(
                1.0,
                TAU_U
                / (
                    disagreement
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

            # ----------------------------------------------
            # HARD PSEUDO-LABEL TARGET
            #
            # Each selected anchor receives the teacher's
            # highest-probability class as a one-hot target.
            #
            # This is classification-only.
            # No box/localization pseudo-target is used.
            # ----------------------------------------------

            pseudo_class = (
                soft_target.argmax(
                    dim=1,
                    keepdim=True
                )
            )

            hard_target = torch.zeros_like(
                soft_target
            )

            hard_target.scatter_(
                dim=1,
                index=pseudo_class,
                value=1.0
            )

            class_ids = (
                pseudo_class
                .reshape(-1)
                .detach()
                .cpu()
                .numpy()
            )

            for cls in class_ids:
                pseudo_class_counts[
                    int(cls)
                ] += 1


        # ----------------------------------------------------
        # OBJECTIVE A — FROZEN EXP-017 SOFT CONSISTENCY
        # ----------------------------------------------------

        soft_loss, soft_grad = (
            objective_gradient(
                dark_x=dark_x,
                bright_x=bright_x,
                gather_idx=gather_idx,
                target=soft_target,
                anchor_weights=anchor_weights,
                uncertainty_weight=uncertainty_weight
            )
        )

        soft_norm = grad_norm(
            soft_grad
        )


        # ----------------------------------------------------
        # OBJECTIVE B — HARD TEACHER PSEUDO-LABEL
        # ----------------------------------------------------

        hard_loss, hard_grad = (
            objective_gradient(
                dark_x=dark_x,
                bright_x=bright_x,
                gather_idx=gather_idx,
                target=hard_target,
                anchor_weights=anchor_weights,
                uncertainty_weight=uncertainty_weight
            )
        )

        hard_norm = grad_norm(
            hard_grad
        )


        ratio = (
            hard_norm
            / (
                soft_norm
                + EPS
            )
        )

        grad_cos = cosine(
            soft_grad,
            hard_grad
        )


        reliabilities.append(
            reliability
        )

        uncertainty_weights.append(
            uncertainty_weight
        )

        soft_losses.append(
            soft_loss
        )

        hard_losses.append(
            hard_loss
        )

        soft_grad_norms.append(
            soft_norm
        )

        hard_grad_norms.append(
            hard_norm
        )

        grad_ratios.append(
            ratio
        )

        cosines.append(
            grad_cos
        )


        writer.writerow([
            index,
            str(path),
            repr(reliability),
            repr(disagreement),
            repr(uncertainty_weight),
            repr(soft_loss),
            repr(soft_norm),
            repr(hard_loss),
            repr(hard_norm),
            repr(ratio),
            repr(grad_cos)
        ])


        if (
            index % 100 == 0
            or index == len(paths)
        ):
            print(
                f"[{index}/{len(paths)}] "
                f"soft_g={soft_norm:.8e} "
                f"hard_g={hard_norm:.8e} "
                f"ratio={ratio:.4f} "
                f"cos={grad_cos:.4f}"
            )


# ============================================================
# SUMMARY
# ============================================================

soft_g = np.asarray(
    soft_grad_norms,
    dtype=np.float64
)

hard_g = np.asarray(
    hard_grad_norms,
    dtype=np.float64
)

ratios = np.asarray(
    grad_ratios,
    dtype=np.float64
)

cos_arr = np.asarray(
    cosines,
    dtype=np.float64
)

soft_l = np.asarray(
    soft_losses,
    dtype=np.float64
)

hard_l = np.asarray(
    hard_losses,
    dtype=np.float64
)

rel_arr = np.asarray(
    reliabilities,
    dtype=np.float64
)

weight_arr = np.asarray(
    uncertainty_weights,
    dtype=np.float64
)


def describe(x):
    return {
        "mean": float(np.nanmean(x)),
        "median": float(np.nanmedian(x)),
        "p25": float(np.nanpercentile(x, 25)),
        "p75": float(np.nanpercentile(x, 75)),
        "min": float(np.nanmin(x)),
        "max": float(np.nanmax(x))
    }


soft_grad_stats = describe(
    soft_g
)

hard_grad_stats = describe(
    hard_g
)

ratio_stats = describe(
    ratios
)

cos_stats = describe(
    cos_arr
)

soft_loss_stats = describe(
    soft_l
)

hard_loss_stats = describe(
    hard_l
)


summary = f"""
EXP-020 PSEUDO-LABEL OBJECTIVE SIGNAL AUDIT
===========================================

Classification:
LABEL-FREE DIAGNOSTIC ONLY

Source checkpoint:
{SOURCE}

Source SHA256:
{sha256(SOURCE)}

Frozen selected D4 manifest:
{SELECTED_MANIFEST}

Selected-manifest SHA256:
{sha256(SELECTED_MANIFEST)}

Images audited:
{len(paths)}

Frozen tau_R:
{TAU_R}

Top-k anchors:
{TOPK}

Frozen tau_U:
{TAU_U}

Dark factor:
{DARK_FACTOR}

Bright factor:
{BRIGHT_FACTOR}

Trainable scope for gradient measurement:
model.23.cv3 only

Trainable parameters:
{trainable_count}


OBJECTIVE A
-----------
EXP-017 soft fixed-teacher consistency.

Soft gradient norm:
mean   = {soft_grad_stats["mean"]}
median = {soft_grad_stats["median"]}
p25    = {soft_grad_stats["p25"]}
p75    = {soft_grad_stats["p75"]}
min    = {soft_grad_stats["min"]}
max    = {soft_grad_stats["max"]}

Soft loss:
mean   = {soft_loss_stats["mean"]}
median = {soft_loss_stats["median"]}


OBJECTIVE B
-----------
Hard teacher-derived one-hot pseudo-label
classification on the same top-25 anchors.

Hard gradient norm:
mean   = {hard_grad_stats["mean"]}
median = {hard_grad_stats["median"]}
p25    = {hard_grad_stats["p25"]}
p75    = {hard_grad_stats["p75"]}
min    = {hard_grad_stats["min"]}
max    = {hard_grad_stats["max"]}

Hard loss:
mean   = {hard_loss_stats["mean"]}
median = {hard_loss_stats["median"]}


HARD / SOFT GRADIENT-NORM RATIO
-------------------------------
mean   = {ratio_stats["mean"]}
median = {ratio_stats["median"]}
p25    = {ratio_stats["p25"]}
p75    = {ratio_stats["p75"]}
min    = {ratio_stats["min"]}
max    = {ratio_stats["max"]}


GRADIENT DIRECTION COSINE
-------------------------
mean   = {cos_stats["mean"]}
median = {cos_stats["median"]}
p25    = {cos_stats["p25"]}
p75    = {cos_stats["p75"]}
min    = {cos_stats["min"]}
max    = {cos_stats["max"]}


PSEUDO-LABEL CLASS COUNTS
-------------------------
car        = {pseudo_class_counts[0]}
truck      = {pseudo_class_counts[1]}
bus        = {pseudo_class_counts[2]}
motorcycle = {pseudo_class_counts[3]}


OTHER LABEL-FREE STATISTICS
---------------------------
Mean reliability:
{rel_arr.mean()}

Mean uncertainty weight:
{weight_arr.mean()}


SAFETY
------
Ground-truth labels accessed:
NO

Target AP computed:
NO

Optimizer created:
NO

Parameter update:
NO

Checkpoint saved:
NO

Frozen thresholds changed:
NO

This audit measures objective signal only.
It does NOT establish that pseudo-label adaptation
improves detection performance.
""".strip()


SUMMARY_OUT.write_text(
    summary + "\n",
    encoding="utf-8"
)


print()
print(summary)

print()
print("CSV:")
print(CSV_OUT)

print()
print("SUMMARY:")
print(SUMMARY_OUT)

print()
print("AUDIT STATUS")
print("------------")
print("Ground-truth labels accessed: NO")
print("Target AP computed: NO")
print("Parameter update: NO")
print("Checkpoint saved: NO")
print("AUDIT COMPLETE")
