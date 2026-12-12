"""
EXP-039 scheduled-update runner DRAFT.

STATUS:
    NON-EXECUTABLE PREPARATION ARTIFACT.

IMPORTANT:
    - No experiment execution is authorized by this file.
    - Frozen EXP-037 remains untouched.
    - Frozen schedules are external inputs.
    - Reliability is diagnostic only.
    - The predetermined schedule controls parameter updates.

Planned execution structure:

    seed
      |
      v
    frozen schedule
      |
      v
    sequence_name -> scheduled frame ordinals
      |
      v
    chronological frame loop
      |
      +--> prediction
      +--> D043 filtering
      +--> ByteTrack
      +--> reliability diagnostic
      +--> pre-update teacher observation
      |
      +--> scheduled?
             |
             +--> NO  -> memory refresh only
             |
             +--> YES -> adaptation update

This file is intentionally a preparation artifact and must not
execute the experiment.
"""

from pathlib import Path
import hashlib
import importlib.util


EXP039_EXPERIMENT_ID = "EXP-039"

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SCHEDULE_ROOT = (
    PROJECT_ROOT
    / "experiments"
    / "milestone_3A_ctta"
    / "development"
    / "EXP-039_PREP_schedules"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "experiments"
    / "milestone_3A_ctta"
    / "development"
    / "EXP-039"
)

SEQUENCE_ROOT = (
    OUTPUT_ROOT
    / "sequence_results"
)


SUPPORTED_SEEDS = (
    42,
    43,
    44,
)


SCHEDULE_PATHS = {
    seed:
        SCHEDULE_ROOT
        / f"schedule_seed_{seed}.json"
    for seed in SUPPORTED_SEEDS
}


def load_frozen_schedule(
    seed: int,
):
    """
    Load a frozen EXP-039 schedule through the hash-pinned validator.

    Resolve the validator relative to this file, verify its
    SHA-256 before importing it, and delegate schedule validation.
    No schedule generation or reseeding is performed.
    """
    if seed not in SUPPORTED_SEEDS:
        raise ValueError(
            f"Unsupported EXP-039 seed: {seed}"
        )

    validator_path = (
        Path(__file__).resolve().parent
        / "validate_schedule.py"
    )

    expected_validator_sha256 = (
        "1E91114E089F6747DE5E64440145B542A926C6B5DDD5E364CBAE1649428556B7"
    )

    actual_validator_sha256 = (
        hashlib.sha256(
            validator_path.read_bytes()
        ).hexdigest().upper()
    )

    if actual_validator_sha256 != expected_validator_sha256:
        raise RuntimeError(
            "EXP-039 frozen validator SHA-256 mismatch."
        )

    validator_spec = (
        importlib.util.spec_from_file_location(
            "exp039_schedule_validator",
            validator_path,
        )
    )

    if validator_spec is None or validator_spec.loader is None:
        raise RuntimeError(
            "Unable to load EXP-039 frozen validator."
        )

    validator = importlib.util.module_from_spec(
        validator_spec
    )

    validator_spec.loader.exec_module(
        validator
    )

    return validator.load_and_validate_schedule(
        SCHEDULE_PATHS[seed],
        seed,
    )


def scheduled_frame_set(
    schedule,
    sequence_name: str,
):
    """
    Return the frozen scheduled frame ordinals for one sequence.

    Frame indices are zero-based chronological ordinals.
    """
    matches = [
        entry
        for entry in schedule["sequences"]
        if entry["sequence_name"] == sequence_name
    ]

    if len(matches) != 1:
        raise RuntimeError(
            "EXP-039 schedule must contain exactly one "
            f"entry for sequence {sequence_name!r}."
        )

    entry = matches[0]

    selected = entry[
        "selected_frame_indices"
    ]

    expected_budget = int(
        entry["historical_update_budget"]
    )

    if len(selected) != expected_budget:
        raise RuntimeError(
            f"{sequence_name}: schedule length "
            "does not match historical update budget."
        )

    if selected != sorted(set(selected)):
        raise RuntimeError(
            f"{sequence_name}: scheduled frame ordinals "
            "are not strictly increasing and unique."
        )

    frame_count = int(
        entry["frame_count"]
    )

    if not all(
        0 <= int(index) < frame_count
        for index in selected
    ):
        raise RuntimeError(
            f"{sequence_name}: scheduled frame ordinal "
            "is outside the sequence frame range."
        )

    return frozenset(
        int(index)
        for index in selected
    )


def is_scheduled_frame(
    scheduled_frames,
    sequence_local_ordinal: int,
) -> bool:
    """
    Pure predetermined schedule gate.

    Reliability is deliberately not consulted.
    """
    return (
        int(sequence_local_ordinal)
        in scheduled_frames
    )



def prepare_exp039_sequence(seed, sequence_name, chronological_frame_count):
    """Prepare one validated schedule without running adaptation."""
    import importlib.util

    helper_path = (
        Path(__file__).resolve().parent
        / "exp039_sequence_schedule_init_draft.py"
    )

    expected_helper_hash = (
        "A7E54D49D2813628E80DFF96FFA82EBD0DC305C3E7E6C620FB4BB18D1F306392"
    )

    actual_hash = hashlib.sha256(
        helper_path.read_bytes()
    ).hexdigest().upper()

    if actual_hash != expected_helper_hash:
        raise RuntimeError("EXP-039 preparation helper hash mismatch.")

    spec = importlib.util.spec_from_file_location(
        "exp039_verified_sequence_helper",
        helper_path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load EXP-039 preparation helper.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    schedule = load_frozen_schedule(seed)

    return module.prepare_sequence_schedule(
        schedule=schedule,
        sequence_name=sequence_name,
        chronological_frame_count=chronological_frame_count,
        scheduled_frame_set=scheduled_frame_set,
    )



def validate_exp039_sequence_accounting(prepared, counters):
    """Validate recorded counters without executing adaptation."""
    helper_path = (
        Path(__file__).resolve().parent
        / "exp039_sequence_accounting_draft.py"
    )

    expected_hash = (
        "D1C9C2F5948D5C52BD5E42E52E9EF8DF657623BB2AB69455D6EA7B9A02E2E97B"
    )

    actual_hash = hashlib.sha256(
        helper_path.read_bytes()
    ).hexdigest().upper()

    if actual_hash != expected_hash:
        raise RuntimeError("EXP-039 accounting helper hash mismatch.")

    spec = importlib.util.spec_from_file_location(
        "exp039_verified_accounting_helper",
        helper_path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load EXP-039 accounting helper.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.validate_sequence_accounting(
        prepared,
        counters,
    )



def load_exp039_frame_contract():
    """Load the verified, pure chronological accounting contract."""
    contract_path = (
        Path(__file__).resolve().parent
        / "exp039_chronological_accounting_contract_draft.py"
    )

    expected_hash = (
        "2F14CC635B238F40796737C85CE89956AE1A394E947F84AC0AB31C1A50B8A6BD"
    )

    actual_hash = hashlib.sha256(
        contract_path.read_bytes()
    ).hexdigest().upper()

    if actual_hash != expected_hash:
        raise RuntimeError("EXP-039 frame-contract hash mismatch.")

    spec = importlib.util.spec_from_file_location(
        "exp039_verified_frame_contract",
        contract_path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load EXP-039 frame contract.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def new_exp039_frame_counters():
    """Create independent, sequence-local accounting counters."""
    return load_exp039_frame_contract().new_frame_counters()


def record_exp039_frame(counters, **observations):
    """Validate and record one chronological frame observation."""
    return load_exp039_frame_contract().record_frame(
        counters,
        **observations,
    )


def run_sequence_exp039(
    xml_path: Path,
    schedule,
):
    """
    Planned EXP-039 sequence interface.

    This deliberately does not contain executable adaptation logic.
    """
    raise NotImplementedError(
        "EXP-039 runner draft is non-executable."
    )


def run_full_exp039(
    seed: int,
):
    """
    Planned EXP-039 full-run interface.

    No execution is authorized in this draft.
    """
    raise NotImplementedError(
        "EXP-039 runner draft is non-executable."
    )




# ------------------------------------------------------------------
# FROZEN EXP-037 run_sequence REFERENCE ? NOT EXECUTED
# ------------------------------------------------------------------
# Source hash verified before extraction.
# This reference is retained only for interface comparison.
# ------------------------------------------------------------------

def _frozen_exp037_run_sequence_reference(
    xml_path: Path,
):

    sequence_name = (
        xml_path.stem
    )

    image_dir = (
        IMAGE_ROOT
        / sequence_name
    )

    images = (
        exp035.ordered_images(
            image_dir
        )
    )

    annotations = (
        parse_sequence_xml(
            xml_path
        )
    )

    eligible_frames = set(
        int(x)
        for x
        in annotations
        .xml_present_frames
    )

    print()
    print(
        "=" * 80
    )

    print(
        "SEQUENCE=",
        sequence_name,
    )

    print(
        "CHRONOLOGICAL_FRAMES=",
        len(
            images
        ),
    )

    print(
        "XML_PRESENT_FRAMES=",
        len(
            eligible_frames
        ),
    )

    print(
        "MODEL_RESET=SOURCE_EXP001_UNFUSED"
    )

    print(
        "TRACKER_RESET=PER_CLASS_BYTETRACK"
    )

    print(
        "=" * 80
    )


    load_start = (
        time.perf_counter()
    )

    adaptation_state = (
        initialize_adaptation_state()
    )

    assessor_wrapper = (
        adaptation_state[
            "assessor_wrapper"
        ]
    )

    assessor = (
        adaptation_state[
            "assessor"
        ]
    )

    teacher_wrapper = (
        adaptation_state[
            "teacher_wrapper"
        ]
    )

    teacher = (
        adaptation_state[
            "teacher"
        ]
    )

    student_wrapper = (
        adaptation_state[
            "student_wrapper"
        ]
    )

    student = (
        adaptation_state[
            "student"
        ]
    )

    optimizer = (
        adaptation_state[
            "optimizer"
        ]
    )

    structure_before = (
        adaptation_state[
            "student_structure"
        ]
    )

    # Preserve the validated EXP-036C scoring path:
    # frame-t prediction is always produced by the
    # current pre-update student.
    wrapper = student_wrapper
    model = student

    model_load_seconds = (
        time.perf_counter()
        - load_start
    )

    for wrapper_label, state_wrapper in (
        ("assessor", assessor_wrapper),
        ("teacher", teacher_wrapper),
        ("student", student_wrapper),
    ):
        if state_wrapper.predictor is not None:
            raise RuntimeError(
                f"{wrapper_label}: predictor unexpectedly "
                "created during sequence reset."
            )


    tracker = PerClassByteTrack(
        class_ids=
            PRIMARY_CLASS_IDS
    )


    predictions_by_frame = {}

    track_lists = (
        new_track_lists()
    )

    tracker_counts = {
        class_name: {
            "input": 0,
            "output": 0,
        }
        for class_name
        in (
            "car",
            "bus",
        )
    }


    source_prediction_count = 0
    raw_primary_count = 0
    degenerate_count = 0
    positive_area_count = 0

    inference_seconds = 0.0

    reliability_evaluated_frames = 0
    reliability_accepted_frames = 0
    reliability_rejected_frames = 0

    optimizer_steps = 0
    ema_updates = 0

    reliability_sum = 0.0
    reliability_min = None
    reliability_max = None

    adaptation_loss_sum = 0.0
    adaptation_loss_count = 0

    max_nonzero_gradient_tensors = 0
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

    pipeline_start = (
        time.perf_counter()
    )


    for index, image_path in enumerate(
        images,
        start=1,
    ):

        frame_num = (
            exp035.frame_number(
                image_path
            )
        )


        synchronize_cuda()

        inference_start = (
            time.perf_counter()
        )

        prediction = (
            predict_primary_frame_with_provenance(
                model,
                image_path,
                device="cuda:0",
            )
        )

        synchronize_cuda()

        inference_seconds += (
            time.perf_counter()
            - inference_start
        )


        if (
            prediction[
                "original_shape"
            ]
            != exp035
            .EXPECTED_ORIG_SHAPE
        ):
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "unexpected original image shape."
            )


        source_prediction_count += int(
            prediction[
                "source_prediction_count"
            ]
        )


        filtered = (
            filter_degenerate_postclip_predictions(
                prediction[
                    "boxes"
                ],
                prediction[
                    "confidences"
                ],
                prediction[
                    "classes"
                ],
            )
        )


        if (
            filtered
            .raw_primary_prediction_count
            != int(
                prediction[
                    "primary_prediction_count"
                ]
            )
        ):
            raise RuntimeError(
                f"{sequence_name} frame {frame_num}: "
                "D043 raw-primary accounting mismatch."
            )


        raw_primary_count += int(
            filtered
            .raw_primary_prediction_count
        )

        degenerate_count += int(
            filtered
            .degenerate_postclip_count
        )

        positive_area_count += int(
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

            predictions_by_frame[
                frame_num
            ] = {
                "boxes":
                    filtered.boxes,

                "confidences":
                    filtered.confidences,

                "classes":
                    filtered.classes,
            }


        frame_tracking = (
            tracker.update(
                filtered.boxes,
                filtered.confidences,
                filtered.classes,
                orig_shape=
                    exp035
                    .EXPECTED_ORIG_SHAPE,
            )
        )


        append_track_outputs(
            track_lists,
            frame_num,
            frame_tracking,
            tracker_counts,
        )


        # D055 causal order:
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

        reliability = float(
            adaptation_result[
                "reliability"
            ]
        )

        reliability_evaluated_frames += 1
        reliability_sum += reliability

        reliability_min = (
            reliability
            if reliability_min is None
            else min(
                reliability_min,
                reliability,
            )
        )

        reliability_max = (
            reliability
            if reliability_max is None
            else max(
                reliability_max,
                reliability,
            )
        )

        if adaptation_result[
            "accepted"
        ]:
            reliability_accepted_frames += 1
        else:
            reliability_rejected_frames += 1

        if adaptation_result[
            "optimizer_step"
        ]:
            optimizer_steps += 1

        if adaptation_result[
            "ema_update"
        ]:
            ema_updates += 1

        if adaptation_result[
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
            max_nonzero_gradient_tensors,
            int(
                adaptation_result[
                    "nonzero_gradient_tensor_count"
                ]
            ),
        )

        forbidden_gradient_tensors_total += int(
            adaptation_result[
                "forbidden_gradient_tensor_count"
            ]
        )


        if (
            index == 1
            or index % 100 == 0
            or index == len(
                images
            )
        ):
            print(
                f"{sequence_name}: "
                f"{index}/{len(images)}"
            )


    synchronize_cuda()

    pipeline_wall_seconds = (
        time.perf_counter()
        - pipeline_start
    )


    if (
        reliability_evaluated_frames
        != len(
            images
        )
    ):
        raise RuntimeError(
            f"{sequence_name}: reliability frame-count mismatch."
        )

    if (
        reliability_accepted_frames
        + reliability_rejected_frames
        != reliability_evaluated_frames
    ):
        raise RuntimeError(
            f"{sequence_name}: reliability gate accounting mismatch."
        )

    if (
        optimizer_steps
        != reliability_accepted_frames
        or ema_updates
        != reliability_accepted_frames
        or adaptation_loss_count
        != reliability_accepted_frames
    ):
        raise RuntimeError(
            f"{sequence_name}: accepted/update accounting mismatch."
        )

    if (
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
        != degenerate_count
        + positive_area_count
    ):
        raise RuntimeError(
            f"{sequence_name}: "
            "D043 accounting invariant failed."
        )


    detection_result = (
        evaluate_sequence_predictions(
            annotations,
            predictions_by_frame,
        )
    )

    if (
        int(
            detection_result[
                "evaluated_frames"
            ]
        )
        != len(
            eligible_frames
        )
    ):
        raise RuntimeError(
            f"{sequence_name}: "
            "detection evaluator frame mismatch."
        )


    tracking_payload = (
        exp035.finalize_payload(
            track_lists
        )
    )

    tracking_metrics = (
        exp035.evaluate_saved_sequence(
            xml_path,
            tracking_payload,
        )
    )


    structure_after = (
        verify_unfused_structure(
            model
        )
    )


    if wrapper.predictor is not None:
        raise RuntimeError(
            f"{sequence_name}: "
            "predictor unexpectedly created."
        )


    if (
        structure_before[
            "batchnorm2d_count"
        ]
        != 81
        or structure_after[
            "batchnorm2d_count"
        ]
        != 81
    ):
        raise RuntimeError(
            f"{sequence_name}: "
            "unfused BN structure changed."
        )


    if (
        structure_before[
            "cv3_parameter_tensor_count"
        ]
        != 42
        or structure_after[
            "cv3_parameter_tensor_count"
        ]
        != 42
    ):
        raise RuntimeError(
            f"{sequence_name}: "
            "cv3 tensor structure changed."
        )


    summary = {
        "experiment_id":
            EXPERIMENT_ID,

        "sequence_name":
            sequence_name,

        "model_reset":
            "SOURCE_EXP001_UNFUSED_PER_SEQUENCE",

        "tracker_reset":
            "PER_CLASS_BYTETRACK_PER_SEQUENCE",

        "chronological_image_frames":
            len(
                images
            ),

        "xml_present_frames":
            len(
                eligible_frames
            ),

        "xml_omitted_frames":
            (
                len(
                    images
                )
                - len(
                    eligible_frames
                )
            ),

        "evaluated_frames":
            int(
                detection_result[
                    "evaluated_frames"
                ]
            ),

        "primary_gt_count":
            int(
                detection_result[
                    "primary_gt_count"
                ]
            ),

        "retained_predictions":
            int(
                detection_result[
                    "retained_predictions"
                ]
            ),

        "suppressed_predictions":
            int(
                detection_result[
                    "suppressed_predictions"
                ]
            ),

        "source_prediction_count_all_frames":
            source_prediction_count,

        "raw_primary_prediction_count_all_frames":
            raw_primary_count,

        "degenerate_postclip_count_all_frames":
            degenerate_count,

        "positive_area_prediction_count_all_frames":
            positive_area_count,

        "tracker_accounting":
            tracker_counts,

        "adaptation": {
            "enabled":
                True,

            "causal_order":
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
                TAU_R,

            "topk_reliability":
                TOPK_R,

            "topk_teacher":
                TOPK_T,

            "reliability_evaluated_frames":
                reliability_evaluated_frames,

            "accepted_frames":
                reliability_accepted_frames,

            "rejected_frames":
                reliability_rejected_frames,

            "acceptance_fraction":
                (
                    reliability_accepted_frames
                    / reliability_evaluated_frames
                    if reliability_evaluated_frames > 0
                    else None
                ),

            "optimizer_steps":
                optimizer_steps,

            "ema_updates":
                ema_updates,

            "reliability_mean":
                (
                    reliability_sum
                    / reliability_evaluated_frames
                    if reliability_evaluated_frames > 0
                    else None
                ),

            "reliability_min":
                reliability_min,

            "reliability_max":
                reliability_max,

            "adaptation_loss_mean":
                (
                    adaptation_loss_sum
                    / adaptation_loss_count
                    if adaptation_loss_count > 0
                    else None
                ),

            "adaptation_loss_count":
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
                max_nonzero_gradient_tensors,

            "forbidden_gradient_tensor_count_total":
                forbidden_gradient_tensors_total,

            "trainable_tensor_count":
                adaptation_state[
                    "trainable_tensor_count"
                ],

            "trainable_parameter_count":
                adaptation_state[
                    "trainable_parameter_count"
                ],

            "ema_alpha":
                EMA_ALPHA,

            "adam_lr":
                ADAM_LR,
        },

        "tracking_metrics": {
            class_name:
                exp035.metric_headline(
                    tracking_metrics[
                        class_name
                    ]
                )
            for class_name
            in (
                "car",
                "bus",
            )
        },

        "model_load_seconds":
            model_load_seconds,

        "inference_seconds_all_chronological_frames":
            inference_seconds,

        "inference_fps_all_chronological_frames":
            (
                len(
                    images
                )
                / inference_seconds
                if inference_seconds > 0
                else None
            ),

        "pipeline_wall_seconds":
            pipeline_wall_seconds,

        "pipeline_fps":
            (
                len(
                    images
                )
                / pipeline_wall_seconds
                if pipeline_wall_seconds > 0
                else None
            ),

        "unfused_structure": {
            "batchnorm2d_count":
                structure_after[
                    "batchnorm2d_count"
                ],

            "cv3_parameter_tensor_count":
                structure_after[
                    "cv3_parameter_tensor_count"
                ],

            "predictor_created":
                False,
        },
    }


    del tracker

    del optimizer

    del assessor
    del teacher
    del student

    del assessor_wrapper
    del teacher_wrapper
    del student_wrapper

    del model
    del wrapper

    del adaptation_state

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


    return (
        detection_result,
        tracking_payload,
        summary,
        tracking_metrics,
    )


def classify_exp039_sequence_outcome(
    *,
    exception_occurred,
    optimizer_step_started,
    ema_update_completed,
    accounting_valid,
):
    """Load and invoke the verified pure failure-handling contract."""
    contract_path = (
        Path(__file__).resolve().parent
        / "exp039_failure_handling_contract_draft.py"
    )
    expected_hash = (
        "80099DDBC045D77891344AF3587C6A0"
        "FF5BAAE24174EB5B221434704F6AECB80"
    )

    actual_hash = hashlib.sha256(
        contract_path.read_bytes()
    ).hexdigest().upper()

    if actual_hash != expected_hash:
        raise RuntimeError(
            "EXP-039 failure-handling contract integrity failure."
        )

    spec = importlib.util.spec_from_file_location(
        "exp039_verified_failure_contract",
        contract_path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Cannot load EXP-039 failure-handling contract."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.classify_sequence_outcome(
        exception_occurred=exception_occurred,
        optimizer_step_started=optimizer_step_started,
        ema_update_completed=ema_update_completed,
        accounting_valid=accounting_valid,
    )


def classify_exp039_frame_outcome(
    *,
    scheduled,
    optimizer_step_started,
    optimizer_step_completed,
    ema_update_started,
    ema_update_completed,
    memory_refreshed,
    exception_occurred,
):
    """Invoke the SHA-verified pure per-frame failure contract."""
    contract_path = (
        Path(__file__).resolve().parent
        / "exp039_frame_failure_contract_draft.py"
    )

    expected_hash = (
        "01FF96094740F3CE6AC3C8FE5049ECFC"
        "68003EA91DBCCA15E69305E74DE3A818"
    )

    actual_hash = hashlib.sha256(
        contract_path.read_bytes()
    ).hexdigest().upper()

    if actual_hash != expected_hash:
        raise RuntimeError(
            "EXP-039 per-frame failure contract integrity failure."
        )

    spec = importlib.util.spec_from_file_location(
        "exp039_verified_frame_failure_contract",
        contract_path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Cannot load EXP-039 per-frame failure contract."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.classify_frame_outcome(
        scheduled=scheduled,
        optimizer_step_started=optimizer_step_started,
        optimizer_step_completed=optimizer_step_completed,
        ema_update_started=ema_update_started,
        ema_update_completed=ema_update_completed,
        memory_refreshed=memory_refreshed,
        exception_occurred=exception_occurred,
    )


def load_exp039_completion_contract():
    """Load the SHA-verified pure completion contract."""
    helper_path = (
        Path(__file__).resolve().parent
        / "exp039_sequence_completion_contract_draft.py"
    )

    expected_hash = (
        "D18501E3E9A4BA382338747762261486"
        "026CCBEB43A0A3285C68FEC49FAD065F"
    )

    actual_hash = hashlib.sha256(
        helper_path.read_bytes()
    ).hexdigest().upper()

    if actual_hash != expected_hash:
        raise RuntimeError(
            "EXP-039 sequence-completion contract integrity failure."
        )

    spec = importlib.util.spec_from_file_location(
        "exp039_verified_completion_contract",
        helper_path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Cannot load EXP-039 sequence-completion contract."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def new_exp039_completion_state():
    """Create sequence-local chronological completion state."""
    return load_exp039_completion_contract().new_completion_state()


def record_exp039_completed_frame(
    state, *, ordinal, frame_outcome
):
    """Record one successfully validated chronological frame."""
    return load_exp039_completion_contract().record_completed_frame(
        state,
        ordinal=ordinal,
        frame_outcome=frame_outcome,
    )


def validate_exp039_sequence_completion(
    *,
    state,
    prepared,
    accounting_result,
    exception_occurred,
):
    """Check chronological completion and final accounting."""
    return load_exp039_completion_contract().validate_sequence_completion(
        state=state,
        prepared=prepared,
        accounting_result=accounting_result,
        exception_occurred=exception_occurred,
    )


_exp039_stable_loader_module = None


def load_exp039_runtime_abort_contract():
    """Load the verified runtime contract with stable identity."""
    global _exp039_stable_loader_module

    helper_path = (
        Path(__file__).resolve().parent
        / "exp039_stable_runtime_loader_draft.py"
    )

    expected_hash = (
        "D5E0DBE4EC9E5CBBE3A4A556D2960B6F"
        "8CE678B8901D2F984B75DFFCBC77BE95"
    )

    actual_hash = hashlib.sha256(
        helper_path.read_bytes()
    ).hexdigest().upper()

    if actual_hash != expected_hash:
        raise RuntimeError(
            "EXP-039 stable-loader integrity failure."
        )

    if _exp039_stable_loader_module is None:
        spec = importlib.util.spec_from_file_location(
            "exp039_verified_stable_loader",
            helper_path,
        )

        if spec is None or spec.loader is None:
            raise RuntimeError(
                "Cannot load EXP-039 stable loader."
            )

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _exp039_stable_loader_module = module

    return (
        _exp039_stable_loader_module
        .load_stable_runtime_contract()
    )


def validate_exp039_adaptation_result(*, scheduled, result):
    """Validate completed adaptation against frozen scheduling."""
    return (
        load_exp039_runtime_abort_contract()
        .validate_adaptation_result(
            scheduled=scheduled,
            result=result,
        )
    )


def abort_exp039_on_adaptation_exception(exception):
    """Require whole-sequence abortion after adaptation failure."""
    return (
        load_exp039_runtime_abort_contract()
        .abort_on_adaptation_exception(exception)
    )
