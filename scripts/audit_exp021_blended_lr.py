from pathlib import Path
import csv
import hashlib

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
# Label-free numerical LR audit for the proposed blended
# classification objective.
#
# This is NOT EXP-021 adaptation.
#
# It performs isolated one-step optimizer diagnostics from a
# fresh source checkpoint on a deterministic unlabeled sample
# panel.
#
# No ground-truth labels.
# No AP.
# No persistent adapted checkpoint.
# No frozen artifact modification.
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

EXP020_CSV = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\audits\EXP020_pseudolabel_objective_signal"
    r"\objective_signal_audit.csv"
)

OUTPUT_DIR = Path(
    r"experiments\milestone_3A_ctta\development"
    r"\audits\EXP021_blended_lr_audit"
)

CSV_OUT = OUTPUT_DIR / "blended_lr_audit.csv"
SUMMARY_OUT = OUTPUT_DIR / "blended_lr_audit_summary.txt"


EXPECTED_SOURCE_SHA256 = (
    "D870EB51EFB7815FE73F4169924134CCE5AF12BD5714F605AF519C01DD28BA4A"
)

EXPECTED_SELECTED_SHA256 = (
    "DD79C1F31D151248F485670F68E52462D46E3610D3185D321AEC2AC65E9AC63E"
)

EXPECTED_EXP020_CSV_SHA256 = (
    "046FB46F7DF7EFE7B6D95D7A3C5FF8B35C398D3BFDC893B9BD2F5EC72A5801DC"
)


DEVICE = torch.device("cuda:0")
SEED = 42

TAU_R = 0.7732236981391907
TOPK = 25

TAU_U = 0.00043496632133610547

DARK_FACTOR = 0.90
BRIGHT_FACTOR = 1.10

ALPHA_BLEND = 0.0013410653527633687

GRAD_CLIP = 10.0
MOMENTUM = 0.0
WEIGHT_DECAY = 0.0

CANDIDATE_LRS = [
    0.1,
    0.05,
    0.02,
    0.01,
]

EXPECTED_SELECTED_IMAGES = 1396
EXPECTED_TRAINABLE_PARAMS = 181004

EPS = 1e-12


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

for path in (
    SOURCE,
    SELECTED_MANIFEST,
    EXP020_CSV,
):
    if not path.exists():
        raise FileNotFoundError(
            f"Required input missing: {path}"
        )


if sha256(SOURCE) != EXPECTED_SOURCE_SHA256:
    raise RuntimeError(
        "Unexpected source checkpoint hash."
    )


if (
    sha256(SELECTED_MANIFEST)
    != EXPECTED_SELECTED_SHA256
):
    raise RuntimeError(
        "Unexpected selected-manifest hash."
    )


if (
    sha256(EXP020_CSV)
    != EXPECTED_EXP020_CSV_SHA256
):
    raise RuntimeError(
        "Unexpected EXP-020 CSV hash."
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

    im = letterbox(
        image=im
    )

    x = im[:, :, ::-1].transpose(
        2,
        0,
        1
    )

    x = np.ascontiguousarray(
        x
    )

    x = (
        torch.from_numpy(x)
        .float()
        .to(DEVICE)
        / 255.0
    )

    return x.unsqueeze(0)


# ============================================================
# LOAD FROZEN EXP-020 ANALYTICAL DATA
# ============================================================

rows = []

with open(
    EXP020_CSV,
    "r",
    encoding="utf-8"
) as f:

    reader = csv.DictReader(f)

    for row in reader:

        soft = float(
            row[
                "soft_consistency_grad_norm"
            ]
        )

        hard = float(
            row[
                "hard_pseudolabel_grad_norm"
            ]
        )

        cosine = float(
            row[
                "gradient_cosine"
            ]
        )

        soft_component = (
            (1.0 - ALPHA_BLEND)
            * soft
        )

        hard_component = (
            ALPHA_BLEND
            * hard
        )

        blend_sq = (
            soft_component ** 2
            + hard_component ** 2
            + 2.0
            * soft_component
            * hard_component
            * cosine
        )

        blend_sq = max(
            blend_sq,
            0.0
        )

        expected_blend_norm = (
            blend_sq ** 0.5
        )

        blend_to_soft = (
            expected_blend_norm
            / (
                soft
                + EPS
            )
        )

        rows.append({
            "index": int(
                row["index"]
            ),
            "image": row["image"],
            "soft": soft,
            "hard": hard,
            "cosine": cosine,
            "expected_blend_norm":
                expected_blend_norm,
            "blend_to_soft":
                blend_to_soft,
        })


if len(rows) != EXPECTED_SELECTED_IMAGES:
    raise RuntimeError(
        "Unexpected EXP-020 row count: "
        f"{len(rows)}"
    )


manifest_paths = [
    line.strip()
    for line in SELECTED_MANIFEST.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]


if len(manifest_paths) != EXPECTED_SELECTED_IMAGES:
    raise RuntimeError(
        "Unexpected selected-manifest count: "
        f"{len(manifest_paths)}"
    )


csv_paths = [
    row["image"]
    for row in rows
]


if csv_paths != manifest_paths:
    raise RuntimeError(
        "EXP-020 CSV image order does not exactly "
        "match the frozen selected manifest."
    )


# ============================================================
# DETERMINISTIC STRESS PANEL
# ============================================================
#
# Select:
# - closest to median blend/soft amplification
# - closest to p75
# - closest to p95
# - maximum amplification
# - minimum soft/hard cosine
#
# No labels are involved.
#
# ============================================================

ratios = np.asarray(
    [
        row["blend_to_soft"]
        for row in rows
    ],
    dtype=np.float64
)

cosines = np.asarray(
    [
        row["cosine"]
        for row in rows
    ],
    dtype=np.float64
)


panel = []


def add_unique(label, row):
    indices = {
        item["row"]["index"]
        for item in panel
    }

    if row["index"] not in indices:
        panel.append({
            "label": label,
            "row": row,
        })


for percentile, label in (
    (50, "ratio_p50"),
    (75, "ratio_p75"),
    (95, "ratio_p95"),
):

    target = float(
        np.percentile(
            ratios,
            percentile
        )
    )

    idx = int(
        np.argmin(
            np.abs(
                ratios - target
            )
        )
    )

    add_unique(
        label,
        rows[idx]
    )


max_ratio_idx = int(
    np.argmax(
        ratios
    )
)

add_unique(
    "ratio_max",
    rows[max_ratio_idx]
)


min_cos_idx = int(
    np.argmin(
        cosines
    )
)

add_unique(
    "cosine_min",
    rows[min_cos_idx]
)


# In the unlikely event of duplicate selections,
# deterministically fill using descending amplification.

if len(panel) < 5:

    order = np.argsort(
        -ratios
    )

    for idx in order:

        add_unique(
            "ratio_high_fill",
            rows[int(idx)]
        )

        if len(panel) == 5:
            break


if len(panel) != 5:
    raise RuntimeError(
        "Could not construct five unique "
        "diagnostic samples."
    )


# ============================================================
# FIXED SOURCE TEACHER
# ============================================================

teacher = YOLO(
    str(SOURCE)
).model.to(DEVICE)

teacher.eval()

for p in teacher.parameters():
    p.requires_grad_(False)


# ============================================================
# TEACHER TARGET CONSTRUCTION
# ============================================================

def make_targets(path):

    clean_x = load_tensor(
        Path(path)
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

    with torch.no_grad():

        _, clean_raw = teacher(
            clean_x
        )

        clean_probs = torch.sigmoid(
            clean_raw["scores"]
        )

        clean_conf, _ = (
            clean_probs.max(
                dim=1
            )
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
                "Stress-panel image is below "
                "the frozen reliability threshold."
            )


        _, dark_teacher_raw = teacher(
            dark_x
        )

        _, bright_teacher_raw = teacher(
            bright_x
        )


        dark_teacher_probs = torch.sigmoid(
            dark_teacher_raw["scores"]
        )

        bright_teacher_probs = torch.sigmoid(
            bright_teacher_raw["scores"]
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


        dark_selected = torch.gather(
            dark_teacher_probs,
            dim=2,
            index=gather_idx
        )

        bright_selected = torch.gather(
            bright_teacher_probs,
            dim=2,
            index=gather_idx
        )


        disagreement = float(
            (
                0.5
                * (
                    (
                        dark_selected
                        - soft_target
                    ).abs().mean()
                    +
                    (
                        bright_selected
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


        blended_target = (
            (1.0 - ALPHA_BLEND)
            * soft_target
            +
            ALPHA_BLEND
            * hard_target
        )


    return {
        "dark_x": dark_x,
        "bright_x": bright_x,
        "gather_idx": gather_idx,
        "blended_target":
            blended_target.detach(),
        "anchor_weights":
            anchor_weights.detach(),
        "uncertainty_weight":
            uncertainty_weight,
        "reliability":
            reliability,
        "disagreement":
            disagreement,
    }


# ============================================================
# ONE-STEP LR DIAGNOSTIC
# ============================================================

def run_one_step(
    tensors,
    lr
):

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


    if (
        trainable_count
        != EXPECTED_TRAINABLE_PARAMS
    ):
        raise RuntimeError(
            "Unexpected cv3 trainable count: "
            f"{trainable_count}"
        )


    before = [
        p.detach().clone()
        for p in trainable
    ]


    base_l2_sq = sum(
        float(
            torch.sum(
                p.detach().double() ** 2
            ).item()
        )
        for p in trainable
    )

    base_l2 = (
        base_l2_sq ** 0.5
    )


    optimizer = torch.optim.SGD(
        trainable,
        lr=lr,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY
    )


    optimizer.zero_grad(
        set_to_none=True
    )


    _, dark_raw = student(
        tensors["dark_x"]
    )

    dark_logits = torch.gather(
        dark_raw["scores"],
        dim=2,
        index=tensors[
            "gather_idx"
        ]
    )

    dark_bce = (
        F.binary_cross_entropy_with_logits(
            dark_logits,
            tensors[
                "blended_target"
            ],
            reduction="none"
        )
    )

    dark_per_anchor = (
        dark_bce.mean(
            dim=1
        )
    )

    dark_loss = (
        0.5
        * tensors[
            "uncertainty_weight"
        ]
        * (
            dark_per_anchor
            * tensors[
                "anchor_weights"
            ]
        ).mean()
    )

    dark_loss.backward()


    del dark_raw
    del dark_logits
    del dark_bce
    del dark_per_anchor


    _, bright_raw = student(
        tensors["bright_x"]
    )

    bright_logits = torch.gather(
        bright_raw["scores"],
        dim=2,
        index=tensors[
            "gather_idx"
        ]
    )

    bright_bce = (
        F.binary_cross_entropy_with_logits(
            bright_logits,
            tensors[
                "blended_target"
            ],
            reduction="none"
        )
    )

    bright_per_anchor = (
        bright_bce.mean(
            dim=1
        )
    )

    bright_loss = (
        0.5
        * tensors[
            "uncertainty_weight"
        ]
        * (
            bright_per_anchor
            * tensors[
                "anchor_weights"
            ]
        ).mean()
    )

    bright_loss.backward()


    total_loss = float(
        (
            dark_loss.detach()
            + bright_loss.detach()
        ).item()
    )


    preclip_grad_norm = float(
        torch.nn.utils.clip_grad_norm_(
            trainable,
            max_norm=GRAD_CLIP
        )
    )


    if not np.isfinite(
        preclip_grad_norm
    ):
        raise RuntimeError(
            "Non-finite gradient norm."
        )


    optimizer.step()


    delta_l2_sq = 0.0
    max_abs_delta = 0.0


    for p, p0 in zip(
        trainable,
        before
    ):

        delta = (
            p.detach()
            - p0
        )

        delta_l2_sq += float(
            torch.sum(
                delta.double() ** 2
            ).item()
        )

        max_abs_delta = max(
            max_abs_delta,
            float(
                delta.abs()
                .max()
                .item()
            )
        )


    delta_l2 = (
        delta_l2_sq ** 0.5
    )

    relative_l2 = (
        delta_l2
        / (
            base_l2
            + EPS
        )
    )


    del optimizer
    del student
    del before

    torch.cuda.empty_cache()


    return {
        "loss":
            total_loss,
        "grad_norm":
            preclip_grad_norm,
        "delta_l2":
            delta_l2,
        "relative_delta_l2":
            relative_l2,
        "max_abs_delta":
            max_abs_delta,
    }


# ============================================================
# RUN AUDIT
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=False
)


results = []


for panel_item in panel:

    label = panel_item["label"]
    row = panel_item["row"]

    print()
    print(
        "=============================================="
    )

    print(
        "SAMPLE:",
        label,
        "| index:",
        row["index"]
    )

    print(
        "blend/soft analytical ratio:",
        row["blend_to_soft"]
    )

    print(
        "soft/hard cosine:",
        row["cosine"]
    )


    tensors = make_targets(
        row["image"]
    )


    for lr in CANDIDATE_LRS:

        result = run_one_step(
            tensors=tensors,
            lr=lr
        )


        expected = (
            row[
                "expected_blend_norm"
            ]
        )

        relative_grad_error = abs(
            result["grad_norm"]
            - expected
        ) / (
            expected
            + EPS
        )


        result_row = {
            "panel_label":
                label,
            "index":
                row["index"],
            "image":
                row["image"],
            "lr":
                lr,
            "reliability":
                tensors[
                    "reliability"
                ],
            "photometric_disagreement":
                tensors[
                    "disagreement"
                ],
            "uncertainty_weight":
                tensors[
                    "uncertainty_weight"
                ],
            "analytical_blend_norm":
                expected,
            "measured_grad_norm":
                result["grad_norm"],
            "relative_grad_error":
                relative_grad_error,
            "loss":
                result["loss"],
            "delta_l2":
                result["delta_l2"],
            "relative_delta_l2":
                result[
                    "relative_delta_l2"
                ],
            "max_abs_delta":
                result[
                    "max_abs_delta"
                ],
        }


        results.append(
            result_row
        )


        print(
            f"lr={lr:.3f} "
            f"grad={result['grad_norm']:.8e} "
            f"expected={expected:.8e} "
            f"grad_err={relative_grad_error:.3e} "
            f"max_delta={result['max_abs_delta']:.8e} "
            f"rel_l2={result['relative_delta_l2']:.8e}"
        )


# ============================================================
# WRITE CSV
# ============================================================

fieldnames = [
    "panel_label",
    "index",
    "image",
    "lr",
    "reliability",
    "photometric_disagreement",
    "uncertainty_weight",
    "analytical_blend_norm",
    "measured_grad_norm",
    "relative_grad_error",
    "loss",
    "delta_l2",
    "relative_delta_l2",
    "max_abs_delta",
]


with open(
    CSV_OUT,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()

    writer.writerows(
        results
    )


# ============================================================
# SUMMARY
# ============================================================

lines = []

lines.append(
    "EXP-021 BLENDED-OBJECTIVE LR AUDIT"
)

lines.append(
    "=================================="
)

lines.append("")

lines.append(
    "Classification:"
)

lines.append(
    "LABEL-FREE NUMERICAL DIAGNOSTIC ONLY"
)

lines.append("")

lines.append(
    f"Source SHA256: {sha256(SOURCE)}"
)

lines.append(
    "EXP-020 CSV SHA256: "
    f"{sha256(EXP020_CSV)}"
)

lines.append("")

lines.append(
    f"alpha_blend: {ALPHA_BLEND}"
)

lines.append(
    f"tau_R: {TAU_R}"
)

lines.append(
    f"tau_U: {TAU_U}"
)

lines.append(
    f"dark_factor: {DARK_FACTOR}"
)

lines.append(
    f"bright_factor: {BRIGHT_FACTOR}"
)

lines.append("")

lines.append(
    "Diagnostic samples: 5"
)

lines.append(
    "Candidate learning rates: "
    + ", ".join(
        str(x)
        for x in CANDIDATE_LRS
    )
)

lines.append("")


for lr in CANDIDATE_LRS:

    subset = [
        x
        for x in results
        if x["lr"] == lr
    ]

    max_delta = max(
        x["max_abs_delta"]
        for x in subset
    )

    max_rel_l2 = max(
        x["relative_delta_l2"]
        for x in subset
    )

    median_delta = float(
        np.median(
            [
                x["max_abs_delta"]
                for x in subset
            ]
        )
    )

    max_grad_error = max(
        x["relative_grad_error"]
        for x in subset
    )


    lines.append(
        f"LR = {lr}"
    )

    lines.append(
        "  median max_abs_delta = "
        f"{median_delta}"
    )

    lines.append(
        "  worst max_abs_delta = "
        f"{max_delta}"
    )

    lines.append(
        "  worst relative L2 delta = "
        f"{max_rel_l2}"
    )

    lines.append(
        "  max analytical/measured "
        "gradient relative error = "
        f"{max_grad_error}"
    )

    lines.append("")


lines.extend([
    "SAFETY",
    "------",
    "Ground-truth labels accessed: NO",
    "Target AP computed: NO",
    "Persistent adapted checkpoint saved: NO",
    "Frozen artifacts modified: NO",
    "",
    "Each LR/sample trial starts from a fresh",
    "EXP-001 source checkpoint.",
    "",
    "This audit does NOT establish detection",
    "performance improvement.",
])


summary = "\n".join(
    lines
)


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
print("Persistent checkpoint saved: NO")
print("AUDIT COMPLETE")
