from pathlib import Path


OUTPUT = Path(
    "experiments/milestone_3A_ctta/development/"
    "m3_exp037_production_path_smoke_diagnostic.py"
)


CONTENT = r'''from pathlib import Path

import numpy as np
import torch

import scripts.run_exp037.run_exp037 as exp037
from scripts.run_exp034.d043_policy import (
    filter_degenerate_postclip_predictions,
)
from scripts.run_exp035.tracking_adapter import PerClassByteTrack


DEVICE = "cuda:0"
SEQUENCE_NAME = "MVI_20011"
FRAME_COUNT = 50

FRAME_PATHS = tuple(
    exp037.IMAGE_ROOT
    / SEQUENCE_NAME
    / f"img{frame_number:05d}.jpg"
    for frame_number in range(1, FRAME_COUNT + 1)
)


def main() -> None:
    print("EXP-037 M3 PRODUCTION-PATH SMOKE DIAGNOSTIC")
    print("=" * 72)
    print(f"SEQUENCE={SEQUENCE_NAME}")
    print(f"FRAME_COUNT={FRAME_COUNT}")
    print("TRAIN_LABELS_ACCESSED=False")
    print("HELD_OUT_TEST_ACCESSED=False")
    print("PRODUCTION_OUTPUT_WRITTEN=False")

    for image_path in FRAME_PATHS:
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Required smoke-test frame not found: {image_path}"
            )

    state = exp037.initialize_adaptation_state()

    assessor = state["assessor"]
    teacher = state["teacher"]
    student = state["student"]
    optimizer = state["optimizer"]

    if state["trainable_tensor_count"] != exp037.EXPECTED_TRAINABLE_TENSORS:
        raise RuntimeError(
            "Trainable tensor count mismatch in production state."
        )

    if state["trainable_parameter_count"] != exp037.EXPECTED_TRAINABLE_PARAMS:
        raise RuntimeError(
            "Trainable parameter count mismatch in production state."
        )

    tracker = PerClassByteTrack(
        class_ids=exp037.PRIMARY_CLASS_IDS,
    )

    previous_memory = {}

    memory_refresh_frames = 0
    strict_pair_frames = 0
    strict_pair_objects = 0

    accepted_frames = 0
    rejected_frames = 0

    optimizer_steps = 0
    ema_updates = 0

    temporal_active_updates = 0
    projection_applied_updates = 0
    norm_bound_applied_updates = 0

    temporal_loss_values = []

    max_nonzero_gradient_tensors = 0
    forbidden_gradient_tensors_total = 0

    first_temporal_frame = None
    first_temporal_pair_count = None
    first_temporal_loss = None

    for frame_ordinal, image_path in enumerate(FRAME_PATHS):
        prediction = exp037.predict_primary_frame_with_provenance(
            student,
            image_path,
            device=DEVICE,
        )

        filtered = filter_degenerate_postclip_predictions(
            prediction["boxes"],
            prediction["confidences"],
            prediction["classes"],
        )

        if (
            filtered.raw_primary_prediction_count
            != int(prediction["primary_prediction_count"])
        ):
            raise RuntimeError(
                f"Frame {frame_ordinal + 1}: "
                "D043 raw-primary accounting mismatch."
            )

        valid_mask = np.asarray(
            filtered.valid_mask,
            dtype=bool,
        )

        if valid_mask.ndim != 1:
            raise RuntimeError(
                f"Frame {frame_ordinal + 1}: "
                "D043 valid_mask must be one-dimensional."
            )

        if len(valid_mask) != len(prediction["i_primary"]):
            raise RuntimeError(
                f"Frame {frame_ordinal + 1}: "
                "D043/provenance input length mismatch."
            )

        i_d043 = np.asarray(
            prediction["i_primary"][valid_mask],
            dtype=np.int64,
        )

        if len(i_d043) != len(filtered.boxes):
            raise RuntimeError(
                f"Frame {frame_ordinal + 1}: "
                "D043/provenance output length mismatch."
            )

        if (
            len(i_d043)
            != int(filtered.positive_area_prediction_count)
        ):
            raise RuntimeError(
                f"Frame {frame_ordinal + 1}: "
                "D043 positive-area/provenance accounting mismatch."
            )

        if i_d043.ndim != 1:
            raise RuntimeError(
                f"Frame {frame_ordinal + 1}: "
                "D043 provenance vector must be one-dimensional."
            )

        if len(i_d043) > 0 and (
            np.any(i_d043 < 0)
            or np.any(i_d043 >= 5040)
        ):
            raise RuntimeError(
                f"Frame {frame_ordinal + 1}: "
                "D043 raw-anchor provenance out of bounds."
            )

        frame_tracking = tracker.update(
            filtered.boxes,
            filtered.confidences,
            filtered.classes,
            orig_shape=exp037.exp035.EXPECTED_ORIG_SHAPE,
        )

        adaptation_result = exp037.adapt_current_frame(
            image_bgr=prediction["image_bgr"],
            sequence_local_ordinal=frame_ordinal,
            assessor=assessor,
            teacher=teacher,
            student=student,
            optimizer=optimizer,
            frame_tracking=frame_tracking,
            filtered=filtered,
            i_d043=i_d043,
            previous_memory=previous_memory,
        )

        if "current_memory" not in adaptation_result:
            raise RuntimeError(
                f"Frame {frame_ordinal + 1}: "
                "production result missing current_memory."
            )

        if "strict_t1_pair_count" not in adaptation_result:
            raise RuntimeError(
                f"Frame {frame_ordinal + 1}: "
                "production result missing strict_t1_pair_count."
            )

        previous_memory = adaptation_result["current_memory"]
        memory_refresh_frames += 1

        strict_pair_count = int(
            adaptation_result["strict_t1_pair_count"]
        )

        if strict_pair_count < 0:
            raise RuntimeError(
                f"Frame {frame_ordinal + 1}: "
                "negative strict t-1 pair count."
            )

        if strict_pair_count > 0:
            strict_pair_frames += 1
            strict_pair_objects += strict_pair_count

        accepted = bool(adaptation_result["accepted"])

        if accepted:
            accepted_frames += 1
        else:
            rejected_frames += 1

        optimizer_step = bool(
            adaptation_result["optimizer_step"]
        )
        ema_update = bool(
            adaptation_result["ema_update"]
        )

        if optimizer_step != ema_update:
            raise RuntimeError(
                f"Frame {frame_ordinal + 1}: "
                "optimizer/EMA update mismatch."
            )

        if optimizer_step != accepted:
            raise RuntimeError(
                f"Frame {frame_ordinal + 1}: "
                "accepted/update contract mismatch."
            )

        if optimizer_step:
            optimizer_steps += 1

        if ema_update:
            ema_updates += 1

        temporal_active = bool(
            adaptation_result["temporal_objective_active"]
        )
        temporal_loss = adaptation_result["temporal_loss"]

        if temporal_active:
            if not accepted:
                raise RuntimeError(
                    f"Frame {frame_ordinal + 1}: "
                    "temporal objective active on rejected frame."
                )

            if strict_pair_count <= 0:
                raise RuntimeError(
                    f"Frame {frame_ordinal + 1}: "
                    "temporal objective active without strict t-1 pair."
                )

            if temporal_loss is None:
                raise RuntimeError(
                    f"Frame {frame_ordinal + 1}: "
                    "active temporal objective missing temporal loss."
                )

            temporal_loss_float = float(temporal_loss)

            if not np.isfinite(temporal_loss_float):
                raise RuntimeError(
                    f"Frame {frame_ordinal + 1}: "
                    "non-finite temporal loss."
                )

            temporal_active_updates += 1
            temporal_loss_values.append(
                temporal_loss_float
            )

            if first_temporal_frame is None:
                first_temporal_frame = frame_ordinal + 1
                first_temporal_pair_count = strict_pair_count
                first_temporal_loss = temporal_loss_float

            m2_norm = adaptation_result["m2_gradient_norm"]
            temporal_norm = adaptation_result[
                "temporal_gradient_norm"
            ]
            final_norm = adaptation_result[
                "final_gradient_norm"
            ]
            auxiliary_dot_m2 = adaptation_result[
                "auxiliary_dot_m2"
            ]

            for label, value in (
                ("m2_gradient_norm", m2_norm),
                ("temporal_gradient_norm", temporal_norm),
                ("final_gradient_norm", final_norm),
                ("auxiliary_dot_m2", auxiliary_dot_m2),
            ):
                if value is None or not np.isfinite(float(value)):
                    raise RuntimeError(
                        f"Frame {frame_ordinal + 1}: "
                        f"invalid {label}."
                    )

            if float(auxiliary_dot_m2) < 0.0:
                dtype_eps = torch.finfo(
                    next(
                        parameter
                        for parameter in student.parameters()
                        if parameter.requires_grad
                    ).dtype
                ).eps

                tolerance = (
                    64.0
                    * dtype_eps
                    * max(
                        float(m2_norm)
                        * float(
                            adaptation_result[
                                "auxiliary_gradient_norm"
                            ]
                        ),
                        1.0,
                    )
                )

                if float(auxiliary_dot_m2) < -tolerance:
                    raise RuntimeError(
                        f"Frame {frame_ordinal + 1}: "
                        "auxiliary gradient conflicts with M2 "
                        "beyond machine-epsilon-derived tolerance."
                    )
        else:
            if temporal_loss is not None:
                raise RuntimeError(
                    f"Frame {frame_ordinal + 1}: "
                    "inactive temporal objective has temporal loss."
                )

        projection_applied = bool(
            adaptation_result["projection_applied"]
        )
        norm_bound_applied = bool(
            adaptation_result["norm_bound_applied"]
        )

        if projection_applied:
            if not temporal_active:
                raise RuntimeError(
                    f"Frame {frame_ordinal + 1}: "
                    "projection applied without temporal objective."
                )
            projection_applied_updates += 1

        if norm_bound_applied:
            if not temporal_active:
                raise RuntimeError(
                    f"Frame {frame_ordinal + 1}: "
                    "norm bound applied without temporal objective."
                )
            norm_bound_applied_updates += 1

        forbidden_count = int(
            adaptation_result[
                "forbidden_gradient_tensor_count"
            ]
        )

        forbidden_gradient_tensors_total += forbidden_count

        if forbidden_count != 0:
            raise RuntimeError(
                f"Frame {frame_ordinal + 1}: "
                "forbidden gradient detected."
            )

        max_nonzero_gradient_tensors = max(
            max_nonzero_gradient_tensors,
            int(
                adaptation_result[
                    "nonzero_gradient_tensor_count"
                ]
            ),
        )

        print(
            f"FRAME={frame_ordinal + 1:02d} "
            f"ACCEPTED={accepted} "
            f"MEMORY={len(previous_memory)} "
            f"STRICT_PAIRS={strict_pair_count} "
            f"TEMPORAL_ACTIVE={temporal_active} "
            f"OPTIMIZER_STEP={optimizer_step} "
            f"EMA_UPDATE={ema_update}"
        )

    if memory_refresh_frames != FRAME_COUNT:
        raise RuntimeError(
            "Strict memory refresh count mismatch."
        )

    if accepted_frames + rejected_frames != FRAME_COUNT:
        raise RuntimeError(
            "Reliability accounting mismatch."
        )

    if optimizer_steps != accepted_frames:
        raise RuntimeError(
            "Optimizer-step count does not match accepted frames."
        )

    if ema_updates != optimizer_steps:
        raise RuntimeError(
            "EMA-update count does not match optimizer steps."
        )

    if strict_pair_frames <= 0:
        raise RuntimeError(
            "Smoke prefix produced no strict t-1 pair frame."
        )

    if strict_pair_objects <= 0:
        raise RuntimeError(
            "Smoke prefix produced no strict t-1 object pair."
        )

    if temporal_active_updates <= 0:
        raise RuntimeError(
            "Smoke prefix did not exercise the temporal objective."
        )

    if len(temporal_loss_values) != temporal_active_updates:
        raise RuntimeError(
            "Temporal-loss accounting mismatch."
        )

    if projection_applied_updates > temporal_active_updates:
        raise RuntimeError(
            "Projection count exceeds temporal-active updates."
        )

    if norm_bound_applied_updates > temporal_active_updates:
        raise RuntimeError(
            "Norm-bound count exceeds temporal-active updates."
        )

    if forbidden_gradient_tensors_total != 0:
        raise RuntimeError(
            "Forbidden-gradient total must remain zero."
        )

    print()
    print("=" * 72)
    print("SMOKE_DIAGNOSTIC_SUMMARY")
    print(f"MEMORY_REFRESH_FRAMES={memory_refresh_frames}")
    print(f"ACCEPTED_FRAMES={accepted_frames}")
    print(f"REJECTED_FRAMES={rejected_frames}")
    print(f"OPTIMIZER_STEPS={optimizer_steps}")
    print(f"EMA_UPDATES={ema_updates}")
    print(f"STRICT_PAIR_FRAMES={strict_pair_frames}")
    print(f"STRICT_PAIR_OBJECTS={strict_pair_objects}")
    print(f"TEMPORAL_ACTIVE_UPDATES={temporal_active_updates}")
    print(
        f"PROJECTION_APPLIED_UPDATES="
        f"{projection_applied_updates}"
    )
    print(
        f"NORM_BOUND_APPLIED_UPDATES="
        f"{norm_bound_applied_updates}"
    )
    print(
        f"MAX_NONZERO_GRADIENT_TENSORS="
        f"{max_nonzero_gradient_tensors}"
    )
    print(
        f"FORBIDDEN_GRADIENT_TENSORS_TOTAL="
        f"{forbidden_gradient_tensors_total}"
    )
    print(f"FIRST_TEMPORAL_FRAME={first_temporal_frame}")
    print(
        f"FIRST_TEMPORAL_PAIR_COUNT="
        f"{first_temporal_pair_count}"
    )
    print(
        f"FIRST_TEMPORAL_LOSS="
        f"{first_temporal_loss}"
    )
    print("TRAIN_LABELS_ACCESSED=False")
    print("TARGET_LABEL_TUNING=False")
    print("HELD_OUT_TEST_ACCESSED=False")
    print("PRODUCTION_OUTPUT_WRITTEN=False")
    print("EXP037_PRODUCTION_PATH_SMOKE=PASS")


if __name__ == "__main__":
    main()
'''


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing diagnostic: {OUTPUT}"
        )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        CONTENT,
        encoding="utf-8",
        newline="\n",
    )

    print("M3_PRODUCTION_SMOKE_DIAGNOSTIC_CREATED=PASS")
    print(f"OUTPUT={OUTPUT}")


if __name__ == "__main__":
    main()