from pathlib import Path
import hashlib


TARGET = Path("scripts/run_exp037/run_exp037.py")

EXPECTED_PRE_SEQUENCE_SHA256 = (
    "31BF48FA91F7CC5F98CFD71F71FC7D2161D2BE314CC58003AA47577A8F34BF32"
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


if not TARGET.is_file():
    raise FileNotFoundError(TARGET)

actual_sha256 = sha256_file(TARGET)

if actual_sha256 != EXPECTED_PRE_SEQUENCE_SHA256:
    raise RuntimeError(
        "EXP-037 pre-sequence runner hash mismatch: "
        f"expected={EXPECTED_PRE_SEQUENCE_SHA256}, "
        f"actual={actual_sha256}"
    )


text = TARGET.read_text(encoding="utf-8")


def replace_once(old: str, new: str, label: str) -> None:
    global text

    count = text.count(old)

    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one source block, found {count}."
        )

    text = text.replace(old, new, 1)


# -------------------------------------------------------------------------
# 1. Sequence-local temporal memory and M3 accounting.
# -------------------------------------------------------------------------

old = '''    max_nonzero_gradient_tensors = 0
    forbidden_gradient_tensors_total = 0


    synchronize_cuda()
'''

new = '''    max_nonzero_gradient_tensors = 0
    forbidden_gradient_tensors_total = 0

    # D055 strict temporal state is sequence-local and must never cross
    # a UA-DETRAC sequence boundary.
    previous_memory = {}

    temporal_memory_refresh_frames = 0
    strict_t1_pair_frames = 0
    strict_t1_pair_objects_total = 0

    temporal_active_updates = 0
    temporal_loss_sum = 0.0
    temporal_loss_count = 0

    projection_applied_updates = 0
    norm_bound_applied_updates = 0


    synchronize_cuda()
'''

replace_once(
    old,
    new,
    "sequence-local M3 state insertion",
)


# -------------------------------------------------------------------------
# 2. Replace inherited EXP-036 prediction call with provenance-preserving
#    prediction. Detection semantics remain frozen; only raw-anchor indices
#    are retained for D055 temporal correspondence.
# -------------------------------------------------------------------------

old = '''        prediction = (
            predict_primary_frame_unfused(
                model,
                image_path,
                device="cuda:0",
            )
        )
'''

new = '''        prediction = (
            predict_primary_frame_with_provenance(
                model,
                image_path,
                device="cuda:0",
            )
        )
'''

replace_once(
    old,
    new,
    "provenance-preserving prediction call",
)


# -------------------------------------------------------------------------
# 3. Propagate the frozen D043 positive-area mask to the raw-anchor
#    provenance vector. D043 itself remains unchanged.
# -------------------------------------------------------------------------

old = '''        positive_area_count += int(
            filtered
            .positive_area_prediction_count
        )


        if frame_num in eligible_frames:
'''

new = '''        positive_area_count += int(
            filtered
            .positive_area_prediction_count
        )

        valid_mask = np.asarray(
            filtered.valid_mask,
            dtype=bool,
        )

        if valid_mask.ndim != 1:
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "D043 valid_mask must be one-dimensional."
            )

        if len(valid_mask) != len(
            prediction["i_primary"]
        ):
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "D043/provenance input length mismatch."
            )

        i_d043 = np.asarray(
            prediction["i_primary"][valid_mask],
            dtype=np.int64,
        )

        if len(i_d043) != len(filtered.boxes):
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "D043/provenance output length mismatch."
            )

        if len(i_d043) != int(
            filtered.positive_area_prediction_count
        ):
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "D043 positive-area/provenance accounting mismatch."
            )

        if i_d043.ndim != 1:
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "D043 provenance vector must be one-dimensional."
            )

        if len(i_d043) > 0 and (
            np.any(i_d043 < 0)
            or np.any(i_d043 >= 5040)
        ):
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "D043 raw-anchor provenance out of bounds."
            )


        if frame_num in eligible_frames:
'''

replace_once(
    old,
    new,
    "D043 provenance propagation",
)


# -------------------------------------------------------------------------
# 4. Replace the inherited M2 adaptation call with the D055 M3 call.
#    ByteTrack has already consumed frame t before this point.
# -------------------------------------------------------------------------

old = '''        # D049 causal order:
        # frame-t prediction and ByteTrack consumption are complete.
        # Only now may frame t update the student/EMA state for t+1.
        adaptation_result = (
            adapt_current_frame(
                image_path=image_path,
                sequence_local_ordinal=(
                    index - 1
                ),
                assessor=assessor,
                teacher=teacher,
                student=student,
                optimizer=optimizer,
            )
        )
'''

new = '''        # D055 causal order:
        # frame-t prediction, D043 filtering, and ByteTrack consumption
        # are complete before reliability/adaptation. The pre-update EMA
        # teacher observation is then formed for strict t-1 memory.
        adaptation_result = (
            adapt_current_frame(
                image_bgr=prediction[
                    "image_bgr"
                ],
                sequence_local_ordinal=(
                    index - 1
                ),
                assessor=assessor,
                teacher=teacher,
                student=student,
                optimizer=optimizer,
                frame_tracking=frame_tracking,
                filtered=filtered,
                i_d043=i_d043,
                previous_memory=previous_memory,
            )
        )

        # D055 memory replacement occurs on every chronological frame,
        # including reliability-rejected frames.
        previous_memory = adaptation_result[
            "current_memory"
        ]

        temporal_memory_refresh_frames += 1

        strict_t1_pair_count = int(
            adaptation_result[
                "strict_t1_pair_count"
            ]
        )

        if strict_t1_pair_count < 0:
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "negative strict t-1 pair count."
            )

        if strict_t1_pair_count > 0:
            strict_t1_pair_frames += 1
            strict_t1_pair_objects_total += (
                strict_t1_pair_count
            )
'''

replace_once(
    old,
    new,
    "D055 adaptation call and memory refresh",
)


# -------------------------------------------------------------------------
# 5. Add temporal/projection accounting after inherited M2 loss accounting.
# -------------------------------------------------------------------------

old = '''        if adaptation_result[
            "loss"
        ] is not None:
            adaptation_loss_sum += float(
                adaptation_result[
                    "loss"
                ]
            )
            adaptation_loss_count += 1

        max_nonzero_gradient_tensors = max(
'''

new = '''        if adaptation_result[
            "loss"
        ] is not None:
            adaptation_loss_sum += float(
                adaptation_result[
                    "loss"
                ]
            )
            adaptation_loss_count += 1

        temporal_active = bool(
            adaptation_result[
                "temporal_objective_active"
            ]
        )

        temporal_loss = adaptation_result[
            "temporal_loss"
        ]

        if temporal_active:
            if not adaptation_result["accepted"]:
                raise RuntimeError(
                    f"{sequence_name} frame {frame_num}: "
                    "temporal objective active on rejected frame."
                )

            if strict_t1_pair_count <= 0:
                raise RuntimeError(
                    f"{sequence_name} frame {frame_num}: "
                    "temporal objective active without strict t-1 pair."
                )

            if temporal_loss is None:
                raise RuntimeError(
                    f"{sequence_name} frame {frame_num}: "
                    "active temporal objective missing temporal loss."
                )

            temporal_active_updates += 1
            temporal_loss_sum += float(
                temporal_loss
            )
            temporal_loss_count += 1
        else:
            if temporal_loss is not None:
                raise RuntimeError(
                    f"{sequence_name} frame {frame_num}: "
                    "inactive temporal objective has temporal loss."
                )

        if adaptation_result[
            "projection_applied"
        ]:
            if not temporal_active:
                raise RuntimeError(
                    f"{sequence_name} frame {frame_num}: "
                    "projection applied without temporal objective."
                )
            projection_applied_updates += 1

        if adaptation_result[
            "norm_bound_applied"
        ]:
            if not temporal_active:
                raise RuntimeError(
                    f"{sequence_name} frame {frame_num}: "
                    "norm bound applied without temporal objective."
                )
            norm_bound_applied_updates += 1

        max_nonzero_gradient_tensors = max(
'''

replace_once(
    old,
    new,
    "M3 temporal accounting",
)


# -------------------------------------------------------------------------
# 6. Add D055 sequence-level invariants while preserving every inherited
#    M2 invariant.
# -------------------------------------------------------------------------

old = '''    if (
        forbidden_gradient_tensors_total
        != 0
    ):
        raise RuntimeError(
            f"{sequence_name}: forbidden adaptive gradient detected."
        )


    if (
        raw_primary_count
'''

new = '''    if (
        forbidden_gradient_tensors_total
        != 0
    ):
        raise RuntimeError(
            f"{sequence_name}: forbidden adaptive gradient detected."
        )

    if (
        temporal_memory_refresh_frames
        != len(images)
    ):
        raise RuntimeError(
            f"{sequence_name}: temporal memory refresh mismatch."
        )

    if temporal_loss_count != temporal_active_updates:
        raise RuntimeError(
            f"{sequence_name}: temporal loss/update accounting mismatch."
        )

    if (
        temporal_active_updates
        > reliability_accepted_frames
    ):
        raise RuntimeError(
            f"{sequence_name}: temporal updates exceed accepted frames."
        )

    if (
        projection_applied_updates
        > temporal_active_updates
        or norm_bound_applied_updates
        > temporal_active_updates
    ):
        raise RuntimeError(
            f"{sequence_name}: M3 gradient-rule accounting mismatch."
        )

    if (
        strict_t1_pair_frames
        > temporal_memory_refresh_frames
    ):
        raise RuntimeError(
            f"{sequence_name}: strict t-1 pair-frame accounting mismatch."
        )


    if (
        raw_primary_count
'''

replace_once(
    old,
    new,
    "D055 sequence invariants",
)


# -------------------------------------------------------------------------
# 7. Replace the inherited M2 causal-order declaration and add explicit
#    D055 temporal-method metadata.
# -------------------------------------------------------------------------

old = '''            "causal_order":
                (
                    "predict_t -> D043/filter -> ByteTrack_t -> "
                    "reliability_t -> optional update_t -> EMA_t -> t+1"
                ),

            "same_frame_reprediction":
                False,

            "sequence_local_reset":
                True,

            "tau_R":
'''

new = '''            "causal_order":
                (
                    "predict_t -> D043/filter -> ByteTrack_t -> "
                    "reliability_t -> "
                    "EMA_teacher_observation_preupdate_t -> "
                    "optional_M2+temporal_update_t -> "
                    "optional_EMA_parameter_update_t -> "
                    "memory_t -> t+1"
                ),

            "same_frame_reprediction":
                False,

            "sequence_local_reset":
                True,

            "temporal_memory_semantics":
                (
                    "STRICT_T_MINUS_1_REPLACE_EVERY_FRAME_"
                    "INCLUDING_REJECTED"
                ),

            "temporal_key":
                "(primary_class_id, track_id)",

            "temporal_target":
                "DETACHED_PREUPDATE_EMA_TEACHER",

            "temporal_student_view":
                "SAME_M2_PHOTOMETRIC_STUDENT_FORWARD",

            "temporal_objective":
                "BERNOULLI_JS_ALL_4_SOURCE_SCORE_CHANNELS",

            "gradient_combination":
                (
                    "GLOBAL_M2_ANCHORED_CONFLICT_PROJECTION_"
                    "WITH_NORM_BOUNDING"
                ),

            "gradient_space_parameter_count":
                EXPECTED_TRAINABLE_PARAMS,

            "tau_R":
'''

replace_once(
    old,
    new,
    "D055 adaptation metadata",
)


# -------------------------------------------------------------------------
# 8. Add M3 sequence counters to the adaptation summary without replacing
#    inherited M2 accounting.
# -------------------------------------------------------------------------

old = '''            "adaptation_loss_count":
                adaptation_loss_count,

            "max_nonzero_gradient_tensor_count":
'''

new = '''            "adaptation_loss_count":
                adaptation_loss_count,

            "temporal_memory_refresh_frames":
                temporal_memory_refresh_frames,

            "strict_t1_pair_frames":
                strict_t1_pair_frames,

            "strict_t1_pair_objects_total":
                strict_t1_pair_objects_total,

            "temporal_active_updates":
                temporal_active_updates,

            "accepted_without_temporal_pair_updates":
                (
                    reliability_accepted_frames
                    - temporal_active_updates
                ),

            "temporal_loss_mean":
                (
                    temporal_loss_sum
                    / temporal_loss_count
                    if temporal_loss_count > 0
                    else None
                ),

            "temporal_loss_count":
                temporal_loss_count,

            "projection_applied_updates":
                projection_applied_updates,

            "norm_bound_applied_updates":
                norm_bound_applied_updates,

            "max_nonzero_gradient_tensor_count":
'''

replace_once(
    old,
    new,
    "M3 summary counters",
)


# -------------------------------------------------------------------------
# Final structural guards.
# -------------------------------------------------------------------------

if "predict_primary_frame_unfused(" in text:
    raise RuntimeError(
        "Obsolete predict_primary_frame_unfused call remains in runner."
    )

if text.count(
    "predict_primary_frame_with_provenance("
) != 2:
    raise RuntimeError(
        "Expected exactly one helper definition and one sequence call for "
        "predict_primary_frame_with_provenance."
    )

if text.count(
    "previous_memory = adaptation_result["
) != 1:
    raise RuntimeError(
        "Expected exactly one D055 per-frame memory replacement."
    )

if text.count(
    '"temporal_memory_refresh_frames":'
) != 1:
    raise RuntimeError(
        "Expected exactly one temporal memory summary field."
    )

if text.count(
    '"gradient_combination":'
) != 1:
    raise RuntimeError(
        "Expected exactly one M3 gradient-combination metadata field."
    )


TARGET.write_text(
    text,
    encoding="utf-8",
    newline="\n",
)

print("M3_SEQUENCE_INTEGRATION_TRANSFORM_CREATED=PASS")
print(f"TARGET={TARGET}")
print(
    "PRE_SEQUENCE_SHA256="
    f"{EXPECTED_PRE_SEQUENCE_SHA256}"
)
