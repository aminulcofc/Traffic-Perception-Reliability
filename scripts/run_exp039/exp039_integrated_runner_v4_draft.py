"""
EXP-039 integrated runner working draft.

DRAFT ONLY. NOT AUTHORIZED FOR EXECUTION.

This file preserves the EXP-037 sequence reference as a
starting point. Schedule-controlled adaptation and
transactional sequence-output integration are pending.

Do not execute this reference as EXP-039.
"""

def _exp039_sequence_integration_reference(
    xml_path: Path,
    prepared_schedule: dict,
):

    sequence_name = (
        xml_path.stem
    )

    if type(prepared_schedule) is not dict:
        raise TypeError("Missing verified EXP-039 schedule.")

    scheduled_frames = prepared_schedule["scheduled_frames"]
    historical_update_budget = prepared_schedule[
        "historical_update_budget"
    ]

    if (
        type(scheduled_frames) is not frozenset
        or type(historical_update_budget) is not int
        or historical_update_budget != len(scheduled_frames)
    ):
        raise ValueError("Invalid EXP-039 schedule or budget.")

    if prepared_schedule.get("sequence_name") != sequence_name:
        raise ValueError("EXP-039 sequence mismatch.")


    image_dir = (
        IMAGE_ROOT
        / sequence_name
    )

    images = (
        exp035.ordered_images(
            image_dir
        )
    )

    if len(images) != prepared_schedule["frame_count"]:
        raise ValueError("Frozen EXP-039 frame-count mismatch.")

    if any(
        type(i) is not int or i < 0 or i >= len(images)
        for i in scheduled_frames
    ):
        raise ValueError("Invalid frozen scheduled-frame index.")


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
                scheduled_for_update=(
                    (index - 1) in scheduled_frames
                ),
            )
        )

        # D055 memory replacement occurs on every chronological frame,
        # including unscheduled and reliability-rejected frames.
        scheduled = (index - 1) in scheduled_frames

        if type(adaptation_result) is not dict:
            raise TypeError("Invalid EXP-039 adaptation result.")

        if (
            type(adaptation_result.get("optimizer_step")) is not bool
            or type(adaptation_result.get("ema_update")) is not bool
            or adaptation_result["optimizer_step"] != scheduled
            or adaptation_result["ema_update"] != scheduled
            or (
                adaptation_result.get("loss") is not None
            ) != scheduled
        ):
            raise RuntimeError(
                "EXP-039 scheduled-update invariant violated."
            )

        current_memory = adaptation_result.get("current_memory")

        if type(current_memory) is not dict:
            raise TypeError("Invalid EXP-039 temporal memory.")

        pair_count = adaptation_result.get(
            "strict_t1_pair_count"
        )

        if (
            type(pair_count) is not int
            or pair_count != len(
                previous_memory.keys() & current_memory.keys()
            )
        ):
            raise RuntimeError(
                "EXP-039 strict t-1 memory invariant violated."
            )

        previous_memory = current_memory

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
            if (index - 1) not in scheduled_frames:
                raise RuntimeError(
                    f"{sequence_name} frame {frame_num}: "
                    "temporal objective active on unscheduled frame."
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
        != historical_update_budget
        or ema_updates
        != historical_update_budget
        or adaptation_loss_count
        != historical_update_budget
    ):
        raise RuntimeError(
            f"{sequence_name}: scheduled/update accounting mismatch."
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
        > historical_update_budget
    ):
        raise RuntimeError(
            f"{sequence_name}: temporal updates exceed scheduled budget."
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


    if optimizer_steps != historical_update_budget:
        raise RuntimeError("EXP-039 optimizer budget mismatch.")

    if ema_updates != historical_update_budget:
        raise RuntimeError("EXP-039 EMA budget mismatch.")

    if adaptation_loss_count != historical_update_budget:
        raise RuntimeError("EXP-039 loss-count mismatch.")

    if temporal_memory_refresh_frames != len(images):
        raise RuntimeError("EXP-039 incomplete temporal memory.")

    if reliability_evaluated_frames != len(images):
        raise RuntimeError("EXP-039 incomplete reliability diagnostics.")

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

            "update_selection_policy":
                "FROZEN_RELIABILITY_INDEPENDENT_RANDOM_SCHEDULE",

            "scheduled_update_budget":
                historical_update_budget,

            "schedule_seed":
                prepared_schedule["seed"],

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


def run_sequence_exp039(*args, **kwargs):
    raise NotImplementedError(
        "EXP-039 integration is incomplete; execution prohibited."
    )


def run_full_exp039(*args, **kwargs):
    raise NotImplementedError(
        "EXP-039 integration is incomplete; execution prohibited."
    )
