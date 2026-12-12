from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import inspect
import json
import math
import warnings

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr, wilcoxon

import scripts.run_exp040.run_exp040 as exp040

from src.ua_detrac.annotations import (
    PRIMARY_CLASSES,
    parse_sequence_xml,
)
from src.ua_detrac.evaluator import (
    keep_predictions_outside_ignore,
)


ROOT = Path(".").resolve()

EXP040_ROOT = (
    ROOT
    / "experiments"
    / "milestone_3A_ctta"
    / "development"
    / "EXP-040"
)

DEV_ROOT = (
    ROOT
    / "experiments"
    / "milestone_3A_ctta"
    / "development"
)

M3B_ROOT = (
    ROOT
    / "experiments"
    / "milestone_3B_update_quality"
)

ANALYSIS_ROOT = (
    M3B_ROOT
    / "analysis"
    / "M3B-A"
)

V2_DATASET = (
    ANALYSIS_ROOT
    / "frame_aligned_outcomes_v2.csv"
)

CLOSURE = (
    M3B_ROOT
    / "M3B_SINGLE_UPDATE_BRANCH_CLOSURE.json"
)

DATA_ROOT = Path(
    r"C:\Users\aminu\traffic-ctta-data\UA-DETRAC\working"
)

OUT_ROOT = (
    M3B_ROOT
    / "state_drift"
    / "M3B-STATE-DRIFT-DISCOVERY-v1"
)

RUNNER_PATH = (
    ROOT
    / "scripts"
    / "run_exp040"
    / "run_exp040.py"
)

MAX_SAMPLES_PER_SEQUENCE = 128

BOOTSTRAP_SEED = 20261006
BOOTSTRAP_REPS = 10000

MIN_POINTS_PER_SEQUENCE = 40

PRIMARY_PREDICTOR = (
    "student_source_relative_l2"
)

PRIMARY_OUTCOME = (
    "adaptive_minus_source_soft_iou_f1"
)


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open(
        "rb"
    ) as f:

        for chunk in iter(
            lambda:
                f.read(
                    1024 * 1024
                ),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest().upper()


def find_source_control():
    candidates = sorted(
        p
        for p in DEV_ROOT.iterdir()
        if (
            p.is_dir()
            and p.name.startswith(
                "EXP-036C_"
            )
            and (
                p
                / "sequence_results"
            ).is_dir()
        )
    )

    if len(candidates) != 1:
        raise RuntimeError(
            "Expected exactly one EXP-036C "
            f"source control, found "
            f"{[str(x) for x in candidates]}"
        )

    return candidates[0]


def find_sequence_images(
    sequence_name,
):
    candidates = []

    for directory in DATA_ROOT.rglob(
        sequence_name
    ):

        if not directory.is_dir():
            continue

        images = [
            p
            for p in directory.iterdir()
            if (
                p.is_file()
                and p.suffix.lower()
                in (
                    ".jpg",
                    ".jpeg",
                    ".png",
                )
            )
        ]

        if not images:
            continue

        try:
            images = sorted(
                images,
                key=
                    exp040
                    .exp035
                    .frame_number,
            )
        except Exception:
            continue

        candidates.append(
            (
                directory,
                images,
            )
        )

    if len(candidates) != 1:
        raise RuntimeError(
            f"{sequence_name}: expected one "
            "image directory; found "
            f"{[str(x[0]) for x in candidates]}"
        )

    return candidates[0]


def find_xml(
    sequence_name,
):
    candidates = list(
        DATA_ROOT.rglob(
            f"{sequence_name}.xml"
        )
    )

    if len(candidates) != 1:
        raise RuntimeError(
            f"{sequence_name}: expected one XML; "
            f"found {len(candidates)}"
        )

    return candidates[0]


def filtered_prediction(
    student,
    image_path,
):
    prediction = (
        exp040
        .predict_primary_frame_with_provenance(
            student,
            image_path,
            device="cuda:0",
        )
    )

    filtered = (
        exp040
        .filter_degenerate_postclip_predictions(
            prediction["boxes"],
            prediction["confidences"],
            prediction["classes"],
        )
    )

    valid_mask = np.asarray(
        filtered.valid_mask,
        dtype=bool,
    )

    i_d043 = np.asarray(
        prediction[
            "i_primary"
        ][
            valid_mask
        ],
        dtype=np.int64,
    )

    if (
        len(i_d043)
        != len(
            filtered.boxes
        )
    ):
        raise RuntimeError(
            "D043 provenance mismatch."
        )

    return (
        prediction,
        filtered,
        i_d043,
    )


def source_parameter_reference(
    student,
):
    reference = {}

    total_sq = torch.zeros(
        (),
        device="cuda:0",
        dtype=torch.float64,
    )

    count = 0

    for name, parameter in (
        student.named_parameters()
    ):

        if not parameter.requires_grad:
            continue

        ref = (
            parameter
            .detach()
            .clone()
        )

        reference[name] = ref

        total_sq += (
            ref
            .double()
            .pow(2)
            .sum()
        )

        count += int(
            ref.numel()
        )

    source_l2 = float(
        torch.sqrt(
            total_sq
        ).item()
    )

    if source_l2 <= 0:
        raise RuntimeError(
            "Invalid source trainable norm."
        )

    return (
        reference,
        source_l2,
        count,
    )


def parameter_drift(
    student,
    source_reference,
    source_l2,
):
    total_sq = torch.zeros(
        (),
        device="cuda:0",
        dtype=torch.float64,
    )

    for name, parameter in (
        student.named_parameters()
    ):

        if not parameter.requires_grad:
            continue

        delta = (
            parameter.detach()
            - source_reference[
                name
            ]
        )

        total_sq += (
            delta
            .double()
            .pow(2)
            .sum()
        )

    absolute_l2 = float(
        torch.sqrt(
            total_sq
        ).item()
    )

    relative_l2 = float(
        absolute_l2
        / source_l2
    )

    return (
        absolute_l2,
        relative_l2,
    )


def load_tracking_by_frame(
    path,
):
    by_frame = {}

    with np.load(
        path,
        allow_pickle=False,
    ) as z:

        for class_name in (
            "car",
            "bus",
        ):

            frames = np.asarray(
                z[
                    f"{class_name}_frame_nums"
                ]
            ).reshape(-1)

            boxes = np.asarray(
                z[
                    f"{class_name}_boxes"
                ],
                dtype=np.float32,
            ).reshape(-1, 4)

            confidences = np.asarray(
                z[
                    f"{class_name}_confidences"
                ],
                dtype=np.float32,
            ).reshape(-1)

            if not (
                len(frames)
                == len(boxes)
                == len(confidences)
            ):
                raise RuntimeError(
                    f"Tracking payload mismatch: "
                    f"{path}"
                )

            class_id = float(
                PRIMARY_CLASSES[
                    class_name
                ]
            )

            for i in range(
                len(frames)
            ):

                frame_num = int(
                    frames[i]
                )

                record = (
                    by_frame.setdefault(
                        frame_num,
                        {
                            "boxes": [],
                            "confidences": [],
                            "classes": [],
                        },
                    )
                )

                record[
                    "boxes"
                ].append(
                    boxes[i]
                )

                record[
                    "confidences"
                ].append(
                    float(
                        confidences[i]
                    )
                )

                record[
                    "classes"
                ].append(
                    class_id
                )

    output = {}

    for frame_num, record in (
        by_frame.items()
    ):

        output[
            frame_num
        ] = {
            "boxes":
                np.asarray(
                    record[
                        "boxes"
                    ],
                    dtype=np.float32,
                ).reshape(-1, 4),

            "confidences":
                np.asarray(
                    record[
                        "confidences"
                    ],
                    dtype=np.float32,
                ).reshape(-1),

            "classes":
                np.asarray(
                    record[
                        "classes"
                    ],
                    dtype=np.float32,
                ).reshape(-1),
        }

    return output


def empty_prediction():
    return {
        "boxes":
            np.empty(
                (0, 4),
                dtype=np.float32,
            ),

        "confidences":
            np.empty(
                (0,),
                dtype=np.float32,
            ),

        "classes":
            np.empty(
                (0,),
                dtype=np.float32,
            ),
    }


def iou_matrix(
    boxes_a,
    boxes_b,
):
    a = np.asarray(
        boxes_a,
        dtype=np.float64,
    ).reshape(-1, 4)

    b = np.asarray(
        boxes_b,
        dtype=np.float64,
    ).reshape(-1, 4)

    if (
        len(a) == 0
        or len(b) == 0
    ):
        return np.zeros(
            (
                len(a),
                len(b),
            ),
            dtype=np.float64,
        )

    x1 = np.maximum(
        a[:, None, 0],
        b[None, :, 0],
    )

    y1 = np.maximum(
        a[:, None, 1],
        b[None, :, 1],
    )

    x2 = np.minimum(
        a[:, None, 2],
        b[None, :, 2],
    )

    y2 = np.minimum(
        a[:, None, 3],
        b[None, :, 3],
    )

    iw = np.maximum(
        0.0,
        x2 - x1,
    )

    ih = np.maximum(
        0.0,
        y2 - y1,
    )

    inter = iw * ih

    area_a = (
        np.maximum(
            0.0,
            a[:, 2] - a[:, 0],
        )
        *
        np.maximum(
            0.0,
            a[:, 3] - a[:, 1],
        )
    )

    area_b = (
        np.maximum(
            0.0,
            b[:, 2] - b[:, 0],
        )
        *
        np.maximum(
            0.0,
            b[:, 3] - b[:, 1],
        )
    )

    union = (
        area_a[:, None]
        + area_b[None, :]
        - inter
    )

    return np.divide(
        inter,
        union,
        out=np.zeros_like(
            inter
        ),
        where=(
            union > 0
        ),
    )


def soft_quality(
    annotations,
    gt_map,
    pred_map,
    frame_num,
):
    gt = gt_map.get(
        int(frame_num),
        [],
    )

    gt_boxes = np.asarray(
        [
            item.box
            for item in gt
        ],
        dtype=np.float32,
    ).reshape(-1, 4)

    gt_classes = np.asarray(
        [
            item.class_id
            for item in gt
        ],
        dtype=np.float32,
    ).reshape(-1)

    pred = pred_map.get(
        int(frame_num),
        empty_prediction(),
    )

    boxes = np.asarray(
        pred["boxes"],
        dtype=np.float32,
    ).reshape(-1, 4)

    classes = np.asarray(
        pred["classes"],
        dtype=np.float32,
    ).reshape(-1)

    keep = (
        keep_predictions_outside_ignore(
            boxes,
            annotations.ignored_regions,
        )
    )

    boxes = boxes[
        keep
    ]

    classes = classes[
        keep
    ]

    matched_sum = 0.0

    all_classes = sorted(
        set(
            classes
            .astype(int)
            .tolist()
        )
        |
        set(
            gt_classes
            .astype(int)
            .tolist()
        )
    )

    for class_id in all_classes:

        pred_idx = np.where(
            classes.astype(int)
            == class_id
        )[0]

        gt_idx = np.where(
            gt_classes.astype(int)
            == class_id
        )[0]

        if (
            len(pred_idx) == 0
            or len(gt_idx) == 0
        ):
            continue

        matrix = iou_matrix(
            boxes[
                pred_idx
            ],
            gt_boxes[
                gt_idx
            ],
        )

        row_ind, col_ind = (
            linear_sum_assignment(
                -matrix
            )
        )

        matched_sum += float(
            matrix[
                row_ind,
                col_ind,
            ].sum()
        )

    denominator = (
        len(boxes)
        + len(gt_boxes)
    )

    if denominator == 0:
        return 1.0

    return float(
        2.0
        * matched_sum
        / denominator
    )


def bootstrap_median_ci(
    values,
):
    x = np.asarray(
        values,
        dtype=np.float64,
    )

    median = float(
        np.median(x)
    )

    rng = (
        np.random.default_rng(
            BOOTSTRAP_SEED
        )
    )

    boot = np.empty(
        BOOTSTRAP_REPS,
        dtype=np.float64,
    )

    for i in range(
        BOOTSTRAP_REPS
    ):

        sample = rng.choice(
            x,
            size=len(x),
            replace=True,
        )

        boot[i] = np.median(
            sample
        )

    return (
        median,
        float(
            np.quantile(
                boot,
                0.025,
            )
        ),
        float(
            np.quantile(
                boot,
                0.975,
            )
        ),
    )


# ============================================================
# Preconditions
# ============================================================

for path in (
    V2_DATASET,
    CLOSURE,
    RUNNER_PATH,
):
    if not path.is_file():
        raise FileNotFoundError(
            path
        )


if OUT_ROOT.exists():
    raise RuntimeError(
        "Output already exists; "
        "refusing to overwrite:\n"
        f"{OUT_ROOT}"
    )


OUT_ROOT.mkdir(
    parents=True,
    exist_ok=False,
)


source_control = (
    find_source_control()
)


# ============================================================
# Select deterministic discovery states.
# No outcome values are used for sampling.
# ============================================================

eligible_frames = defaultdict(
    list
)

with V2_DATASET.open(
    "r",
    encoding="utf-8",
    newline="",
) as f:

    reader = csv.DictReader(f)

    for row in reader:

        if (
            row["split"]
            != "discovery"
        ):
            continue

        sequence_name = (
            row[
                "sequence_name"
            ]
        )

        eligible_frames[
            sequence_name
        ].append(
            int(
                row[
                    "frame_t"
                ]
            )
        )


selected_frames = {}

for sequence_name, frames in (
    sorted(
        eligible_frames.items()
    )
):

    frames = sorted(
        set(frames)
    )

    n_select = min(
        MAX_SAMPLES_PER_SEQUENCE,
        len(frames),
    )

    indices = np.unique(
        np.linspace(
            0,
            len(frames) - 1,
            n_select,
            dtype=int,
        )
    )

    selected_frames[
        sequence_name
    ] = [
        frames[i]
        for i in indices
    ]


if len(
    selected_frames
) != 38:
    raise RuntimeError(
        "Expected 38 contributing "
        "discovery sequences, got "
        f"{len(selected_frames)}"
    )


protocol = {
    "experiment":
        "M3B-STATE-DRIFT-DISCOVERY-v1",

    "purpose":
        (
            "Test whether accumulated source-relative "
            "adaptation-state drift predicts deterioration "
            "in matched traffic-perception quality."
        ),

    "scientific_hypothesis":
        (
            "Greater cumulative student displacement from "
            "the frozen source parameters is associated with "
            "worse adaptive-minus-source perception quality."
        ),

    "discovery_only":
        True,

    "validation_outcomes_accessed":
        False,

    "sequence_count":
        len(
            selected_frames
        ),

    "sampling":
        (
            "Up to 128 uniformly spaced temporal-active "
            "optimizer-step states per discovery sequence. "
            "Selection uses only frozen frame eligibility/order, "
            "never quality outcomes."
        ),

    "primary_predictor":
        (
            "Pre-update relative L2 displacement of the "
            "trainable student parameters from their "
            "sequence-initial EXP-001 source values."
        ),

    "primary_outcome":
        (
            "Same-frame EXP-040 minus source-control "
            "CONTINUOUS_SOFT_IOU_F1_V1 quality using "
            "the frozen ByteTrack perception outputs."
        ),

    "temporal_alignment":
        (
            "Frame-t prediction/tracking occurs before "
            "adaptation update t, so pre-update parameter "
            "drift is aligned with frame-t perception quality."
        ),

    "primary_analysis":
        (
            "Within-sequence Spearman correlation between "
            "relative parameter drift and adaptive-minus-source "
            "soft-IoU quality; sequence is the inferential unit."
        ),

    "directional_hypothesis":
        "rho < 0",

    "success_criteria": [
        "median sequence rho < 0",
        "95% sequence-bootstrap CI upper bound < 0",
        "one-sided Wilcoxon signed-rank p < 0.05",
        "at least two-thirds of eligible sequences have rho < 0",
    ],

    "method_decision":
        (
            "PASS authorizes EXP-041 as a prospective "
            "state-drift-control intervention. FAIL rejects "
            "simple source-relative L2 drift as the primary "
            "control variable; no threshold mining follows."
        ),

    "target_labels_used_for_adaptation":
        False,

    "target_labels_used_for_sampling":
        False,

    "train_annotations_used_for_analysis":
        True,

    "held_out_test_access":
        False,

    "input_hashes": {
        "single_update_branch_closure":
            sha256_file(
                CLOSURE
            ),

        "v2_dataset":
            sha256_file(
                V2_DATASET
            ),

        "exp040_runner":
            sha256_file(
                RUNNER_PATH
            ),
    },

    "selected_frames": {
        sequence_name:
            frames

        for sequence_name, frames
        in selected_frames.items()
    },
}


protocol_path = (
    OUT_ROOT
    / "protocol.json"
)

protocol_path.write_text(
    json.dumps(
        protocol,
        indent=2,
    ),
    encoding="utf-8",
)


print("=" * 90)
print(
    "M3B STATE-DRIFT DISCOVERY"
)
print("=" * 90)

print(
    "discovery sequences:",
    len(
        selected_frames
    ),
)

print(
    "selected state observations:",
    sum(
        len(x)
        for x
        in selected_frames.values()
    ),
)

print(
    "validation outcomes accessed:",
    False,
)

print(
    "primary predictor:",
    PRIMARY_PREDICTOR,
)

print(
    "primary outcome:",
    PRIMARY_OUTCOME,
)

print()


# ============================================================
# Replay frozen EXP-040 and measure PRE-UPDATE state drift.
# ============================================================

drift_rows = []


for sequence_index, sequence_name in enumerate(
    sorted(
        selected_frames
    ),
    start=1,
):

    print(
        f"[{sequence_index:02d}/"
        f"{len(selected_frames):02d}] "
        f"{sequence_name}"
    )

    selected_set = set(
        selected_frames[
            sequence_name
        ]
    )

    diag_path = (
        EXP040_ROOT
        / "sequence_results"
        / f"{sequence_name}.diagnostic.json"
    )

    with diag_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        frozen_diag = json.load(f)

    sequence_dir, images = (
        find_sequence_images(
            sequence_name
        )
    )

    frame_nums = [
        int(
            exp040
            .exp035
            .frame_number(p)
        )
        for p in images
    ]

    frozen_frames = [
        int(
            x[
                "frame_num"
            ]
        )
        for x in frozen_diag
    ]

    if (
        frame_nums
        != frozen_frames
    ):
        raise RuntimeError(
            f"{sequence_name}: chronology mismatch."
        )

    state = (
        exp040
        .initialize_adaptation_state()
    )

    assessor = state[
        "assessor"
    ]

    teacher = state[
        "teacher"
    ]

    student = state[
        "student"
    ]

    optimizer = state[
        "optimizer"
    ]

    (
        source_reference,
        source_l2,
        trainable_count,
    ) = source_parameter_reference(
        student
    )

    tracker = (
        exp040
        .PerClassByteTrack(
            class_ids=
                exp040
                .PRIMARY_CLASS_IDS
        )
    )

    previous_memory = {}

    cumulative_steps = 0

    observed_selected = set()


    for index, image_path in enumerate(
        images,
        start=1,
    ):

        frame_num = (
            frame_nums[
                index - 1
            ]
        )

        frozen_record = (
            frozen_diag[
                index - 1
            ]
        )

        is_selected = (
            frame_num
            in selected_set
        )

        if is_selected:

            (
                absolute_drift,
                relative_drift,
            ) = parameter_drift(
                student,
                source_reference,
                source_l2,
            )

        (
            prediction,
            filtered,
            i_d043,
        ) = filtered_prediction(
            student,
            image_path,
        )

        frame_tracking = (
            tracker.update(
                filtered.boxes,
                filtered.confidences,
                filtered.classes,
                orig_shape=
                    exp040
                    .exp035
                    .EXPECTED_ORIG_SHAPE,
            )
        )

        adaptation_result = (
            exp040
            .adapt_current_frame(
                image_bgr=
                    prediction[
                        "image_bgr"
                    ],

                sequence_local_ordinal=
                    index - 1,

                assessor=
                    assessor,

                teacher=
                    teacher,

                student=
                    student,

                optimizer=
                    optimizer,

                frame_tracking=
                    frame_tracking,

                filtered=
                    filtered,

                i_d043=
                    i_d043,

                previous_memory=
                    previous_memory,
            )
        )


        for key in (
            "optimizer_step",
            "temporal_objective_active",
            "strict_t1_pair_count",
            "projection_applied",
            "norm_bound_applied",
        ):

            if (
                adaptation_result[
                    key
                ]
                != frozen_record[
                    key
                ]
            ):
                raise RuntimeError(
                    f"{sequence_name} "
                    f"frame {frame_num}: "
                    f"frozen replay mismatch "
                    f"for {key}"
                )


        if is_selected:

            if not (
                adaptation_result[
                    "optimizer_step"
                ]
                and adaptation_result[
                    "temporal_objective_active"
                ]
            ):
                raise RuntimeError(
                    f"{sequence_name} "
                    f"frame {frame_num}: "
                    "selected state is not "
                    "a temporal optimizer step."
                )

            drift_rows.append({
                "sequence_name":
                    sequence_name,

                "frame_num":
                    int(
                        frame_num
                    ),

                "sequence_local_ordinal":
                    int(
                        index - 1
                    ),

                "cumulative_optimizer_steps_before":
                    int(
                        cumulative_steps
                    ),

                "student_source_absolute_l2":
                    absolute_drift,

                "student_source_relative_l2":
                    relative_drift,

                "source_trainable_l2":
                    source_l2,

                "trainable_parameter_count":
                    trainable_count,

                "reliability":
                    float(
                        adaptation_result[
                            "reliability"
                        ]
                    ),
            })

            observed_selected.add(
                frame_num
            )


        if adaptation_result[
            "optimizer_step"
        ]:
            cumulative_steps += 1


        previous_memory = (
            adaptation_result[
                "current_memory"
            ]
        )


    missing = (
        selected_set
        - observed_selected
    )

    if missing:
        raise RuntimeError(
            f"{sequence_name}: missing selected "
            f"frames {sorted(missing)}"
        )


    del tracker
    del optimizer
    del assessor
    del teacher
    del student
    del state

    torch.cuda.empty_cache()


drift_csv = (
    OUT_ROOT
    / "state_drift_observations.csv"
)

with drift_csv.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            drift_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        drift_rows
    )


# ============================================================
# Align frozen tracker quality with sampled states.
# ============================================================

drift_by_sequence = defaultdict(
    list
)

for row in drift_rows:
    drift_by_sequence[
        row[
            "sequence_name"
        ]
    ].append(row)


aligned_rows = []


for sequence_name in sorted(
    drift_by_sequence
):

    xml_path = find_xml(
        sequence_name
    )

    annotations = (
        parse_sequence_xml(
            xml_path
        )
    )

    gt_map = {
        int(frame_num): []
        for frame_num
        in annotations.xml_present_frames
    }

    for gt in (
        annotations.primary_ground_truth
    ):
        gt_map[
            int(
                gt.frame_num
            )
        ].append(gt)


    adaptive_map = (
        load_tracking_by_frame(
            EXP040_ROOT
            / "sequence_results"
            / (
                f"{sequence_name}"
                ".tracking.npz"
            )
        )
    )


    source_map = (
        load_tracking_by_frame(
            source_control
            / "sequence_results"
            / (
                f"{sequence_name}"
                ".tracking.npz"
            )
        )
    )


    for drift_row in (
        drift_by_sequence[
            sequence_name
        ]
    ):

        frame_num = int(
            drift_row[
                "frame_num"
            ]
        )

        adaptive_quality = (
            soft_quality(
                annotations,
                gt_map,
                adaptive_map,
                frame_num,
            )
        )

        source_quality = (
            soft_quality(
                annotations,
                gt_map,
                source_map,
                frame_num,
            )
        )

        relative_quality = float(
            adaptive_quality
            - source_quality
        )


        aligned_rows.append({
            **drift_row,

            "adaptive_soft_iou_f1":
                adaptive_quality,

            "source_soft_iou_f1":
                source_quality,

            "adaptive_minus_source_soft_iou_f1":
                relative_quality,
        })


aligned_csv = (
    OUT_ROOT
    / "state_drift_quality_aligned.csv"
)

with aligned_csv.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            aligned_rows[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        aligned_rows
    )


# ============================================================
# Primary discovery analysis.
# Sequence is the inferential unit.
# ============================================================

analysis_by_sequence = defaultdict(
    list
)

for row in aligned_rows:
    analysis_by_sequence[
        row[
            "sequence_name"
        ]
    ].append(row)


sequence_results = []


for sequence_name in sorted(
    analysis_by_sequence
):

    rows = (
        analysis_by_sequence[
            sequence_name
        ]
    )

    if (
        len(rows)
        < MIN_POINTS_PER_SEQUENCE
    ):
        continue

    x = np.asarray(
        [
            float(
                r[
                    PRIMARY_PREDICTOR
                ]
            )
            for r in rows
        ],
        dtype=np.float64,
    )

    y = np.asarray(
        [
            float(
                r[
                    PRIMARY_OUTCOME
                ]
            )
            for r in rows
        ],
        dtype=np.float64,
    )


    if (
        len(
            np.unique(x)
        )
        < 2
        or len(
            np.unique(y)
        )
        < 2
    ):
        continue


    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore"
        )

        result = spearmanr(
            x,
            y,
        )


    rho = float(
        result.statistic
    )

    if not math.isfinite(
        rho
    ):
        continue


    sequence_results.append({
        "sequence_name":
            sequence_name,

        "n":
            len(rows),

        "spearman_rho":
            rho,

        "initial_relative_drift":
            float(
                np.min(x)
            ),

        "final_sampled_relative_drift":
            float(
                x[-1]
            ),

        "max_relative_drift":
            float(
                np.max(x)
            ),

        "mean_relative_quality":
            float(
                np.mean(y)
            ),
    })


if len(
    sequence_results
) < 20:
    raise RuntimeError(
        "Too few eligible sequence-level "
        f"effects: {len(sequence_results)}"
    )


sequence_effects = np.asarray(
    [
        x[
            "spearman_rho"
        ]
        for x in sequence_results
    ],
    dtype=np.float64,
)


(
    median_rho,
    ci_low,
    ci_high,
) = bootstrap_median_ci(
    sequence_effects
)


if np.allclose(
    sequence_effects,
    0.0,
):
    one_sided_p = 1.0
else:

    with warnings.catch_warnings():
        warnings.simplefilter(
            "ignore"
        )

        test = wilcoxon(
            sequence_effects,
            zero_method="wilcox",
            alternative="less",
            method="auto",
        )

    one_sided_p = float(
        test.pvalue
    )


negative_count = int(
    np.sum(
        sequence_effects
        < 0
    )
)

positive_count = int(
    np.sum(
        sequence_effects
        > 0
    )
)

zero_count = int(
    np.sum(
        sequence_effects
        == 0
    )
)


negative_fraction = float(
    negative_count
    / len(
        sequence_effects
    )
)


criterion_1 = bool(
    median_rho < 0
)

criterion_2 = bool(
    ci_high < 0
)

criterion_3 = bool(
    one_sided_p < 0.05
)

criterion_4 = bool(
    negative_fraction
    >= (
        2.0 / 3.0
    )
)


passed = bool(
    criterion_1
    and criterion_2
    and criterion_3
    and criterion_4
)


effects_csv = (
    OUT_ROOT
    / "sequence_drift_effects.csv"
)

with effects_csv.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(
            sequence_results[0]
            .keys()
        ),
    )

    writer.writeheader()
    writer.writerows(
        sequence_results
    )


summary = {
    "status":
        (
            "M3B_STATE_DRIFT_DISCOVERY_PASS"
            if passed
            else
            "M3B_STATE_DRIFT_DISCOVERY_FAIL"
        ),

    "primary_predictor":
        PRIMARY_PREDICTOR,

    "primary_outcome":
        PRIMARY_OUTCOME,

    "sampled_observations":
        len(
            aligned_rows
        ),

    "eligible_sequences":
        len(
            sequence_results
        ),

    "median_sequence_spearman_rho":
        median_rho,

    "bootstrap_95_ci":
        [
            ci_low,
            ci_high,
        ],

    "direction_counts": {
        "negative":
            negative_count,

        "positive":
            positive_count,

        "zero":
            zero_count,
    },

    "negative_fraction":
        negative_fraction,

    "one_sided_wilcoxon_p":
        one_sided_p,

    "success_criteria": {
        "median_rho_less_than_zero":
            criterion_1,

        "ci_upper_less_than_zero":
            criterion_2,

        "one_sided_p_less_than_0_05":
            criterion_3,

        "at_least_two_thirds_negative":
            criterion_4,
    },

    "discovery_pass":
        passed,

    "decision":
        (
            "Authorize EXP-041 state-drift-control "
            "intervention."
            if passed
            else
            (
                "Do not use simple source-relative L2 "
                "drift as the primary adaptation-control "
                "variable; do not threshold-mine this result."
            )
        ),

    "validation_outcomes_accessed":
        False,

    "held_out_test_access":
        False,

    "hashes": {
        "protocol":
            sha256_file(
                protocol_path
            ),

        "state_drift_observations":
            sha256_file(
                drift_csv
            ),

        "aligned_dataset":
            sha256_file(
                aligned_csv
            ),

        "sequence_effects":
            sha256_file(
                effects_csv
            ),
    },
}


summary_path = (
    OUT_ROOT
    / "summary.json"
)

summary_path.write_text(
    json.dumps(
        summary,
        indent=2,
    ),
    encoding="utf-8",
)


print()
print("=" * 90)
print(
    "M3B STATE-DRIFT DISCOVERY RESULT"
)
print("=" * 90)

print(
    "sampled observations:",
    summary[
        "sampled_observations"
    ],
)

print(
    "eligible sequences:",
    summary[
        "eligible_sequences"
    ],
)

print(
    "median sequence rho:",
    summary[
        "median_sequence_spearman_rho"
    ],
)

print(
    "95% bootstrap CI:",
    summary[
        "bootstrap_95_ci"
    ],
)

print(
    "direction counts:",
    summary[
        "direction_counts"
    ],
)

print(
    "negative fraction:",
    summary[
        "negative_fraction"
    ],
)

print(
    "one-sided Wilcoxon p:",
    summary[
        "one_sided_wilcoxon_p"
    ],
)

print()
print(
    "criterion median < 0:",
    criterion_1,
)

print(
    "criterion CI upper < 0:",
    criterion_2,
)

print(
    "criterion p < 0.05:",
    criterion_3,
)

print(
    "criterion >=2/3 negative:",
    criterion_4,
)

print()
print(
    "STATE-DRIFT DISCOVERY PASS:",
    passed,
)

print(
    "decision:",
    summary[
        "decision"
    ],
)

print()
print(
    "protocol SHA256:",
    summary[
        "hashes"
    ][
        "protocol"
    ],
)

print(
    "aligned dataset SHA256:",
    summary[
        "hashes"
    ][
        "aligned_dataset"
    ],
)

print(
    "sequence effects SHA256:",
    summary[
        "hashes"
    ][
        "sequence_effects"
    ],
)

print()
print(
    "summary:",
    summary_path,
)

print()
print(
    "M3B STATE-DRIFT DISCOVERY COMPLETE"
)
