from pathlib import Path
import hashlib
import inspect
import json
import math
import time

import numpy as np
import torch

import scripts.run_exp040.run_exp040 as exp040


ROOT = Path(".").resolve()

EXP040_ROOT = (
    ROOT
    / "experiments"
    / "milestone_3A_ctta"
    / "development"
    / "EXP-040"
)

OUT_ROOT = (
    ROOT
    / "experiments"
    / "milestone_3B_update_quality"
    / "counterfactual"
    / "M3B-CF-PILOT-v1"
)

DATA_ROOT = Path(
    r"C:\Users\aminu\traffic-ctta-data\UA-DETRAC\working"
)

SEQUENCE_NAME = "MVI_20011"
SAMPLE_COUNT = 5
SAMPLE_SEED = "M3B-CF-PILOT-v1"

FROZEN_DIAG = (
    EXP040_ROOT
    / "sequence_results"
    / f"{SEQUENCE_NAME}.diagnostic.json"
)

RUNNER_PATH = (
    ROOT
    / "scripts"
    / "run_exp040"
    / "run_exp040.py"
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
            "Expected exactly one image directory "
            f"for {sequence_name}; found "
            + repr(
                [
                    str(x[0])
                    for x
                    in candidates
                ]
            )
        )

    return candidates[0]


def apply_d043(
    prediction,
):
    fn = (
        exp040
        .filter_degenerate_postclip_predictions
    )

    signature = (
        inspect.signature(fn)
    )

    # First try the normal frozen positional interface.
    try:
        return fn(
            prediction["boxes"],
            prediction["confidences"],
            prediction["classes"],
            prediction["original_shape"],
        )

    except TypeError as positional_error:

        mapping = {
            "boxes":
                prediction["boxes"],

            "boxes_xyxy":
                prediction["boxes"],

            "pred_boxes":
                prediction["boxes"],

            "confidences":
                prediction[
                    "confidences"
                ],

            "scores":
                prediction[
                    "confidences"
                ],

            "pred_confidences":
                prediction[
                    "confidences"
                ],

            "classes":
                prediction["classes"],

            "class_ids":
                prediction["classes"],

            "pred_classes":
                prediction["classes"],

            "original_shape":
                prediction[
                    "original_shape"
                ],

            "orig_shape":
                prediction[
                    "original_shape"
                ],

            "image_shape":
                prediction[
                    "original_shape"
                ],
        }

        kwargs = {}

        for name, parameter in (
            signature
            .parameters
            .items()
        ):

            if name in mapping:
                kwargs[
                    name
                ] = mapping[
                    name
                ]

            elif (
                parameter.default
                is inspect.Parameter.empty
            ):
                raise RuntimeError(
                    "Cannot bind frozen D043 "
                    f"parameter {name!r}; "
                    f"signature={signature}; "
                    f"positional error="
                    f"{positional_error}"
                )

        return fn(
            **kwargs
        )


def make_filtered_prediction(
    model,
    image_path,
):
    prediction = (
        exp040
        .predict_primary_frame_with_provenance(
            model,
            image_path,
            device="cuda:0",
        )
    )

    filtered = apply_d043(
        prediction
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
            "D043/provenance length "
            "mismatch."
        )

    return (
        prediction,
        filtered,
        i_d043,
    )


def clone_trainable_state(
    student,
):
    return {
        name:
            parameter
            .detach()
            .clone()

        for name, parameter
        in student.named_parameters()

        if parameter.requires_grad
    }


def restore_trainable_state(
    student,
    state,
):
    named = dict(
        student.named_parameters()
    )

    if set(named).issuperset(
        state
    ) is False:
        raise RuntimeError(
            "Student parameter-name "
            "mismatch during restore."
        )

    with torch.no_grad():
        for name, tensor in (
            state.items()
        ):
            named[
                name
            ].copy_(
                tensor
            )


def close_float(
    a,
    b,
    *,
    rtol=2e-5,
    atol=2e-7,
):
    if (
        a is None
        and b is None
    ):
        return True

    if (
        a is None
        or b is None
    ):
        return False

    a = float(a)
    b = float(b)

    if not (
        math.isfinite(a)
        and math.isfinite(b)
    ):
        return (
            (not math.isfinite(a))
            and
            (not math.isfinite(b))
        )

    return bool(
        np.isclose(
            a,
            b,
            rtol=rtol,
            atol=atol,
        )
    )


def verify_replay_record(
    observed,
    frozen,
    frame_num,
):
    discrete_fields = (
        "accepted",
        "optimizer_step",
        "ema_update",
        "strict_t1_pair_count",
        "temporal_objective_active",
        "projection_applied",
        "norm_bound_applied",
        "current_memory_count",
    )

    for field in (
        discrete_fields
    ):
        if (
            observed.get(field)
            != frozen.get(field)
        ):
            raise RuntimeError(
                f"Replay mismatch at "
                f"frame {frame_num}: "
                f"{field}: "
                f"observed="
                f"{observed.get(field)!r}, "
                f"frozen="
                f"{frozen.get(field)!r}"
            )

    float_fields = (
        "reliability",
        "m2_loss",
        "temporal_loss",
        "m2_gradient_norm",
        "temporal_gradient_norm",
        "pre_projection_dot",
        "post_projection_dot",
        "projected_temporal_norm",
        "auxiliary_gradient_norm",
        "auxiliary_dot_m2",
        "final_gradient_norm",
    )

    for field in float_fields:

        if not close_float(
            observed.get(field),
            frozen.get(field),
        ):
            raise RuntimeError(
                f"Replay floating mismatch "
                f"at frame {frame_num}: "
                f"{field}: "
                f"observed="
                f"{observed.get(field)!r}, "
                f"frozen="
                f"{frozen.get(field)!r}"
            )


if OUT_ROOT.exists():
    raise RuntimeError(
        "Pilot output directory already "
        "exists; refusing to overwrite:\n"
        f"{OUT_ROOT}"
    )

OUT_ROOT.mkdir(
    parents=True,
    exist_ok=False,
)


with FROZEN_DIAG.open(
    "r",
    encoding="utf-8",
) as f:
    frozen_diagnostics = (
        json.load(f)
    )


sequence_dir, images = (
    find_sequence_images(
        SEQUENCE_NAME
    )
)

if (
    len(images)
    != len(
        frozen_diagnostics
    )
):
    raise RuntimeError(
        "Image/diagnostic length mismatch: "
        f"{len(images)} vs "
        f"{len(frozen_diagnostics)}"
    )


frame_nums = [
    int(
        exp040
        .exp035
        .frame_number(p)
    )
    for p in images
]

frozen_frame_nums = [
    int(
        x["frame_num"]
    )
    for x in frozen_diagnostics
]

if (
    frame_nums
    != frozen_frame_nums
):
    raise RuntimeError(
        "Image chronology does not match "
        "frozen EXP-040 diagnostics."
    )


candidate_records = [
    record
    for index, record
    in enumerate(
        frozen_diagnostics
    )
    if (
        bool(
            record[
                "optimizer_step"
            ]
        )
        and bool(
            record[
                "temporal_objective_active"
            ]
        )
        and index + 1
        < len(
            frozen_diagnostics
        )
    )
]


ranked = sorted(
    candidate_records,
    key=lambda r:
        hashlib.sha256(
            (
                SAMPLE_SEED
                + "|"
                + SEQUENCE_NAME
                + "|"
                + str(
                    r[
                        "frame_num"
                    ]
                )
            ).encode(
                "utf-8"
            )
        ).hexdigest(),
)


selected = ranked[
    :SAMPLE_COUNT
]

selected_frames = {
    int(
        x["frame_num"]
    )
    for x in selected
}


protocol = {
    "experiment":
        "M3B-CF-PILOT-v1",

    "purpose":
        (
            "Bit-exact feasibility pilot "
            "for paired immediate "
            "UPDATE-vs-SKIP causal audit."
        ),

    "sequence":
        SEQUENCE_NAME,

    "sample_count":
        SAMPLE_COUNT,

    "sampling_seed":
        SAMPLE_SEED,

    "sampling_rule":
        (
            "SHA256 rank among frozen EXP-040 "
            "temporal-active optimizer-step frames; "
            "GT is not consulted."
        ),

    "selected_frames":
        sorted(
            selected_frames
        ),

    "treatment":
        (
            "canonical EXP-040 optimizer update "
            "at frame t"
        ),

    "counterfactual":
        (
            "temporarily restore exact pre-update "
            "student trainable cv3 parameters, "
            "predict frame t+1 once, then restore "
            "canonical post-update parameters"
        ),

    "outcome_horizon":
        "t+1 only",

    "canonical_trajectory":
        (
            "must remain identical to frozen "
            "EXP-040 after temporary branch"
        ),

    "target_labels_used_for_sampling_or_adaptation":
        False,

    "held_out_test_access":
        False,

    "source_hashes": {
        "exp040_runner":
            sha256_file(
                RUNNER_PATH
            ),

        "frozen_diagnostic":
            sha256_file(
                FROZEN_DIAG
            ),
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


print("=" * 84)
print("M3B COUNTERFACTUAL PILOT")
print("=" * 84)

print(
    "sequence:",
    SEQUENCE_NAME,
)

print(
    "sequence dir:",
    sequence_dir,
)

print(
    "frames:",
    len(images),
)

print(
    "eligible temporal updates:",
    len(
        candidate_records
    ),
)

print(
    "selected frames:",
    sorted(
        selected_frames
    ),
)

print(
    "D043 signature:",
    inspect.signature(
        exp040
        .filter_degenerate_postclip_predictions
    ),
)


# ------------------------------------------------------------
# Initialize canonical EXP-040 state.
# ------------------------------------------------------------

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

tracker = (
    exp040
    .PerClassByteTrack(
        class_ids=
            exp040
            .PRIMARY_CLASS_IDS
    )
)

previous_memory = {}

pending_updated_branch = {}
completed_samples = []

replay_verified_frames = 0

start_time = (
    time.perf_counter()
)


for index, image_path in enumerate(
    images,
    start=1,
):

    frame_num = frame_nums[
        index - 1
    ]

    frozen_record = (
        frozen_diagnostics[
            index - 1
        ]
    )

    (
        prediction,
        filtered,
        i_d043,
    ) = make_filtered_prediction(
        student,
        image_path,
    )


    # --------------------------------------------------------
    # If the previous frame was sampled, the current canonical
    # prediction is the UPDATE branch outcome.
    # --------------------------------------------------------

    if (
        frame_num
        in pending_updated_branch
    ):
        sample = (
            pending_updated_branch
            .pop(
                frame_num
            )
        )

        sample[
            "update_boxes"
        ] = np.asarray(
            filtered.boxes,
            dtype=np.float32,
        )

        sample[
            "update_confidences"
        ] = np.asarray(
            filtered.confidences,
            dtype=np.float32,
        )

        sample[
            "update_classes"
        ] = np.asarray(
            filtered.classes,
            dtype=np.float32,
        )

        sample_path = (
            OUT_ROOT
            / (
                f"{SEQUENCE_NAME}_"
                f"t{sample['frame_t']:05d}_"
                f"next{frame_num:05d}.npz"
            )
        )

        np.savez_compressed(
            sample_path,

            sequence_name=
                np.asarray(
                    SEQUENCE_NAME
                ),

            frame_t=
                np.asarray(
                    sample[
                        "frame_t"
                    ],
                    dtype=np.int32,
                ),

            frame_next=
                np.asarray(
                    frame_num,
                    dtype=np.int32,
                ),

            reliability=
                np.asarray(
                    sample[
                        "reliability"
                    ],
                    dtype=np.float64,
                ),

            strict_t1_pair_count=
                np.asarray(
                    sample[
                        "strict_t1_pair_count"
                    ],
                    dtype=np.int32,
                ),

            m2_loss=
                np.asarray(
                    sample[
                        "m2_loss"
                    ],
                    dtype=np.float64,
                ),

            temporal_loss=
                np.asarray(
                    sample[
                        "temporal_loss"
                    ],
                    dtype=np.float64,
                ),

            m2_gradient_norm=
                np.asarray(
                    sample[
                        "m2_gradient_norm"
                    ],
                    dtype=np.float64,
                ),

            temporal_gradient_norm=
                np.asarray(
                    sample[
                        "temporal_gradient_norm"
                    ],
                    dtype=np.float64,
                ),

            pre_projection_dot=
                np.asarray(
                    sample[
                        "pre_projection_dot"
                    ],
                    dtype=np.float64,
                ),

            projection_applied=
                np.asarray(
                    int(
                        sample[
                            "projection_applied"
                        ]
                    ),
                    dtype=np.int8,
                ),

            norm_bound_applied=
                np.asarray(
                    int(
                        sample[
                            "norm_bound_applied"
                        ]
                    ),
                    dtype=np.int8,
                ),

            skip_boxes=
                sample[
                    "skip_boxes"
                ],

            skip_confidences=
                sample[
                    "skip_confidences"
                ],

            skip_classes=
                sample[
                    "skip_classes"
                ],

            update_boxes=
                sample[
                    "update_boxes"
                ],

            update_confidences=
                sample[
                    "update_confidences"
                ],

            update_classes=
                sample[
                    "update_classes"
                ],
        )

        completed_samples.append(
            {
                "frame_t":
                    int(
                        sample[
                            "frame_t"
                        ]
                    ),

                "frame_next":
                    int(
                        frame_num
                    ),

                "artifact":
                    str(
                        sample_path
                    ),
            }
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


    is_sample = (
        frame_num
        in selected_frames
    )

    pre_trainable = (
        clone_trainable_state(
            student
        )
        if is_sample
        else None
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


    verify_replay_record(
        adaptation_result,
        frozen_record,
        frame_num,
    )

    replay_verified_frames += 1


    previous_memory = (
        adaptation_result[
            "current_memory"
        ]
    )


    # --------------------------------------------------------
    # Counterfactual SKIP branch.
    # Canonical update has already happened.
    # Save canonical post-update parameters, restore pre-update
    # student only, predict t+1, then restore canonical state.
    # Teacher / optimizer / tracker are never changed by branch.
    # --------------------------------------------------------

    if is_sample:

        if not (
            adaptation_result[
                "optimizer_step"
            ]
            and adaptation_result[
                "temporal_objective_active"
            ]
        ):
            raise RuntimeError(
                "Selected frozen update did "
                "not replay as an active update: "
                f"frame {frame_num}"
            )

        if index >= len(images):
            raise RuntimeError(
                "Selected final frame cannot "
                "have t+1 outcome."
            )

        post_trainable = (
            clone_trainable_state(
                student
            )
        )

        restore_trainable_state(
            student,
            pre_trainable,
        )

        next_image_path = (
            images[index]
        )

        next_frame_num = (
            frame_nums[index]
        )

        (
            skip_prediction,
            skip_filtered,
            _,
        ) = make_filtered_prediction(
            student,
            next_image_path,
        )

        del skip_prediction

        restore_trainable_state(
            student,
            post_trainable,
        )


        m2_norm = float(
            adaptation_result[
                "m2_gradient_norm"
            ]
        )

        temporal_norm = float(
            adaptation_result[
                "temporal_gradient_norm"
            ]
        )

        pre_dot = float(
            adaptation_result[
                "pre_projection_dot"
            ]
        )

        gradient_cosine = (
            pre_dot
            / (
                m2_norm
                * temporal_norm
            )
            if (
                m2_norm > 0
                and temporal_norm > 0
            )
            else None
        )

        norm_ratio = (
            temporal_norm
            / m2_norm
            if m2_norm > 0
            else None
        )


        pending_updated_branch[
            next_frame_num
        ] = {
            "frame_t":
                frame_num,

            "reliability":
                float(
                    adaptation_result[
                        "reliability"
                    ]
                ),

            "strict_t1_pair_count":
                int(
                    adaptation_result[
                        "strict_t1_pair_count"
                    ]
                ),

            "m2_loss":
                float(
                    adaptation_result[
                        "m2_loss"
                    ]
                ),

            "temporal_loss":
                float(
                    adaptation_result[
                        "temporal_loss"
                    ]
                ),

            "m2_gradient_norm":
                m2_norm,

            "temporal_gradient_norm":
                temporal_norm,

            "pre_projection_dot":
                pre_dot,

            "gradient_cosine":
                gradient_cosine,

            "temporal_m2_norm_ratio":
                norm_ratio,

            "projection_applied":
                bool(
                    adaptation_result[
                        "projection_applied"
                    ]
                ),

            "norm_bound_applied":
                bool(
                    adaptation_result[
                        "norm_bound_applied"
                    ]
                ),

            "skip_boxes":
                np.asarray(
                    skip_filtered.boxes,
                    dtype=np.float32,
                ),

            "skip_confidences":
                np.asarray(
                    skip_filtered.confidences,
                    dtype=np.float32,
                ),

            "skip_classes":
                np.asarray(
                    skip_filtered.classes,
                    dtype=np.float32,
                ),
        }


    if (
        index == 1
        or index % 100 == 0
        or index == len(images)
    ):
        print(
            f"{SEQUENCE_NAME}: "
            f"{index}/{len(images)} "
            f"| replay_verified="
            f"{replay_verified_frames} "
            f"| samples_complete="
            f"{len(completed_samples)}/"
            f"{SAMPLE_COUNT}"
        )


if pending_updated_branch:
    raise RuntimeError(
        "Unresolved sampled t+1 "
        "branches: "
        + repr(
            sorted(
                pending_updated_branch
            )
        )
    )


if (
    len(completed_samples)
    != SAMPLE_COUNT
):
    raise RuntimeError(
        "Pilot sample count mismatch: "
        f"{len(completed_samples)} "
        f"!= {SAMPLE_COUNT}"
    )


elapsed = (
    time.perf_counter()
    - start_time
)


summary = {
    "status":
        "M3B_CF_PILOT_COMPLETE",

    "sequence":
        SEQUENCE_NAME,

    "chronological_frames":
        len(images),

    "replay_verified_frames":
        replay_verified_frames,

    "replay_exact_decision_match":
        (
            replay_verified_frames
            == len(images)
        ),

    "sample_count":
        len(
            completed_samples
        ),

    "selected_frames":
        sorted(
            selected_frames
        ),

    "completed_samples":
        completed_samples,

    "elapsed_seconds":
        elapsed,

    "target_labels_used":
        False,

    "held_out_test_access":
        False,

    "hashes": {
        "protocol":
            sha256_file(
                protocol_path
            ),

        "exp040_runner":
            sha256_file(
                RUNNER_PATH
            ),

        "frozen_diagnostic":
            sha256_file(
                FROZEN_DIAG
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
print("=" * 84)
print("M3B COUNTERFACTUAL PILOT COMPLETE")
print("=" * 84)

print(
    "replay verified frames:",
    replay_verified_frames,
    "/",
    len(images),
)

print(
    "bit-exact decision replay:",
    summary[
        "replay_exact_decision_match"
    ],
)

print(
    "counterfactual samples:",
    len(
        completed_samples
    ),
)

print(
    "selected frames:",
    sorted(
        selected_frames
    ),
)

print(
    "elapsed seconds:",
    elapsed,
)

print(
    "protocol SHA256:",
    summary[
        "hashes"
    ][
        "protocol"
    ],
)

print(
    "summary:",
    summary_path,
)

print()
print(
    "No EXP-040 artifact was modified."
)
