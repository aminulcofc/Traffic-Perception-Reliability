from pathlib import Path
import hashlib

TARGET = Path("scripts/run_exp037/run_exp037.py")

EXPECTED_PRE_ADAPTATION_SHA256 = (
    "69CA6AE6E6D3F14EFA0A6FF645EB3E64E02F99F1FFCEEB1FD76A9791DBC335DE"
)

raw = TARGET.read_bytes()
actual = hashlib.sha256(raw).hexdigest().upper()

if actual != EXPECTED_PRE_ADAPTATION_SHA256:
    raise RuntimeError(
        "Pre-adaptation runner hash mismatch: "
        f"expected {EXPECTED_PRE_ADAPTATION_SHA256}, got {actual}"
    )

text = raw.decode("utf-8")

start_marker = "def adapt_current_frame("
end_marker = "\ndef run_sequence("

if text.count(start_marker) != 1:
    raise RuntimeError(
        f"Expected exactly one {start_marker!r}; found {text.count(start_marker)}"
    )

if text.count(end_marker) != 1:
    raise RuntimeError(
        f"Expected exactly one {end_marker!r}; found {text.count(end_marker)}"
    )

start = text.index(start_marker)
end = text.index(end_marker, start)

replacement = r'''def adapt_current_frame(
    image_bgr,
    sequence_local_ordinal: int,
    assessor,
    teacher,
    student,
    optimizer,
    frame_tracking,
    filtered,
    i_d043,
    previous_memory: dict,
) -> dict:
    """
    Apply the frozen D055 M3 causal update for frame t.

    Causal lifecycle:
      predict_t -> D043 -> ByteTrack_t -> reliability_t ->
      pre-update EMA observation_t -> optional M2+temporal update_t ->
      optional EMA parameter update_t -> memory_t -> t+1.

    Reliability gates parameter updates only. Observation memory is refreshed
    on every chronological frame, including rejected frames. No same-frame
    replacement prediction is produced.
    """

    if image_bgr is None:
        raise RuntimeError("M3 adaptation received an empty image.")

    reliability, accepted = compute_frozen_reliability(
        assessor,
        image_bgr,
    )

    # D055: current observation must use the pre-update EMA teacher.
    current_teacher_scores = teacher_raw_scores(
        teacher,
        image_bgr,
    )

    current_memory = build_observation_memory(
        frame_tracking,
        filtered,
        i_d043,
        current_teacher_scores,
    )

    common_keys = sorted(
        set(previous_memory.keys())
        & set(current_memory.keys())
    )

    strict_t1_pair_count = len(common_keys)

    result = {
        "reliability":
            float(reliability),

        "accepted":
            bool(accepted),

        "optimizer_step":
            False,

        "ema_update":
            False,

        "loss":
            None,

        "m2_loss":
            None,

        "temporal_loss":
            None,

        "student_factor":
            None,

        "current_memory":
            current_memory,

        "current_memory_count":
            len(current_memory),

        "strict_t1_pair_count":
            strict_t1_pair_count,

        "temporal_objective_active":
            False,

        "projection_applied":
            False,

        "norm_bound_applied":
            False,

        "m2_gradient_norm":
            None,

        "temporal_gradient_norm":
            None,

        "pre_projection_dot":
            None,

        "post_projection_dot":
            None,

        "projected_temporal_norm":
            None,

        "auxiliary_gradient_norm":
            None,

        "auxiliary_dot_m2":
            None,

        "final_gradient_norm":
            None,

        "m2_nonzero_gradient_tensor_count":
            0,

        "temporal_nonzero_gradient_tensor_count":
            0,

        "m2_nonzero_coordinate_count":
            0,

        "temporal_nonzero_coordinate_count":
            0,

        "nonzero_gradient_tensor_count":
            0,

        "forbidden_gradient_tensor_count":
            0,
    }

    # D055: rejected frames do not update parameters or EMA, but the
    # pre-update teacher observation above still becomes memory_t.
    if not accepted:
        return result

    x_clean = preprocess_bgr_unfused(
        image_bgr,
        student,
        device="cuda:0",
    )

    student_factor = (
        EVEN_FACTOR
        if sequence_local_ordinal % 2 == 0
        else ODD_FACTOR
    )

    x_student = torch.clamp(
        x_clean * student_factor,
        min=0.0,
        max=1.0,
    )

    # Preserve the exact M2 teacher target basis, now reusing the already
    # computed pre-update EMA teacher raw scores for this frame.
    with torch.no_grad():
        teacher_probabilities = torch.sigmoid(
            current_teacher_scores
        )

        teacher_anchor_confidence = (
            teacher_probabilities
            .max(dim=1)
            .values[0]
        )

        if teacher_anchor_confidence.numel() < TOPK_T:
            raise RuntimeError(
                "Teacher has fewer anchors than TOPK_T."
            )

        _, teacher_indices = torch.topk(
            teacher_anchor_confidence,
            k=TOPK_T,
            largest=True,
            sorted=True,
        )

        q = (
            teacher_probabilities[
                0,
                :,
                teacher_indices
            ]
            .detach()
            .clone()
        )

        p_entropy = torch.clamp(
            q,
            min=ENTROPY_EPS,
            max=1.0 - ENTROPY_EPS,
        )

        entropy = -(
            p_entropy * torch.log(p_entropy)
            + (1.0 - p_entropy)
            * torch.log(1.0 - p_entropy)
        ) / math.log(2.0)

        anchor_uncertainty = entropy.mean(dim=0)
        anchor_weight = 1.0 - anchor_uncertainty

    optimizer.zero_grad(set_to_none=True)

    student_out = student(x_student)

    if (
        not isinstance(student_out, tuple)
        or len(student_out) < 2
        or not isinstance(student_out[1], dict)
        or "scores" not in student_out[1]
    ):
        raise RuntimeError(
            "Student raw score interface mismatch."
        )

    student_logits_all = student_out[1]["scores"]

    if (
        not torch.is_tensor(student_logits_all)
        or student_logits_all.ndim != 3
        or student_logits_all.shape[0] != 1
        or student_logits_all.shape[1] != 4
    ):
        raise RuntimeError(
            "Student score tensor mismatch."
        )

    if not student_logits_all.requires_grad:
        raise RuntimeError(
            "Student score tensor does not require gradient."
        )

    student_logits = student_logits_all[
        0,
        :,
        teacher_indices
    ]

    per_class_bce = F.binary_cross_entropy_with_logits(
        student_logits,
        q,
        reduction="none",
    )

    per_anchor_bce = per_class_bce.mean(dim=0)

    m2_loss = (
        (anchor_weight * per_anchor_bce).sum()
        / (anchor_weight.sum() + LOSS_EPS)
    )

    if not torch.isfinite(m2_loss).item():
        raise RuntimeError(
            "Non-finite M2 adaptation loss."
        )

    trainable = [
        (name, parameter)
        for name, parameter in student.named_parameters()
        if parameter.requires_grad
    ]

    if len(trainable) != EXPECTED_TRAINABLE_TENSORS:
        raise RuntimeError(
            "M3 native trainable tensor-count mismatch."
        )

    trainable_parameters = [
        parameter
        for _, parameter in trainable
    ]

    if (
        sum(parameter.numel() for parameter in trainable_parameters)
        != EXPECTED_TRAINABLE_PARAMS
    ):
        raise RuntimeError(
            "M3 native trainable coordinate-count mismatch."
        )

    temporal_loss = None

    if strict_t1_pair_count > 0:
        current_raw_anchors = [
            int(current_memory[key]["raw_anchor"])
            for key in common_keys
        ]

        temporal_student_logits = torch.stack(
            [
                student_logits_all[
                    0,
                    :,
                    raw_anchor
                ]
                for raw_anchor in current_raw_anchors
            ],
            dim=0,
        )

        temporal_targets = torch.stack(
            [
                previous_memory[key]["q"]
                for key in common_keys
            ],
            dim=0,
        ).detach()

        if temporal_student_logits.shape != (
            strict_t1_pair_count,
            4,
        ):
            raise RuntimeError(
                "Temporal student-logit shape mismatch."
            )

        if temporal_targets.shape != (
            strict_t1_pair_count,
            4,
        ):
            raise RuntimeError(
                "Temporal target shape mismatch."
            )

        if temporal_targets.requires_grad:
            raise RuntimeError(
                "Temporal targets unexpectedly require gradient."
            )

        temporal_js = bernoulli_js_from_student_logits(
            temporal_student_logits,
            temporal_targets,
        )

        temporal_loss = temporal_js.mean()

        if not torch.isfinite(temporal_loss).item():
            raise RuntimeError(
                "Non-finite temporal JS loss."
            )

    m2_nonzero_gradient_tensor_count = 0
    temporal_nonzero_gradient_tensor_count = 0
    m2_nonzero_coordinate_count = 0
    temporal_nonzero_coordinate_count = 0

    projection_applied = False
    norm_bound_applied = False

    m2_gradient_norm = None
    temporal_gradient_norm = None
    pre_projection_dot = None
    post_projection_dot = None
    projected_temporal_norm = None
    auxiliary_gradient_norm = None
    auxiliary_dot_m2 = None
    final_gradient_norm = None

    if temporal_loss is None:
        # No strict t-1 pair: preserve the exact M2 optimization path.
        m2_loss.backward()

        for _, parameter in trainable:
            gradient = parameter.grad

            if gradient is None:
                continue

            if not torch.isfinite(gradient).all():
                raise RuntimeError(
                    "Non-finite M2 gradient detected."
                )

            if torch.any(gradient != 0).item():
                m2_nonzero_gradient_tensor_count += 1
                m2_nonzero_coordinate_count += int(
                    torch.count_nonzero(
                        gradient
                    ).item()
                )

    else:
        # D055 / frozen M3-C: compute M2 and temporal gradients separately
        # in the single global native-order cv3 gradient space.
        m2_gradients = torch.autograd.grad(
            m2_loss,
            trainable_parameters,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )

        temporal_gradients = torch.autograd.grad(
            temporal_loss,
            trainable_parameters,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )

        if len(m2_gradients) != len(trainable_parameters):
            raise RuntimeError(
                "M2 gradient tuple length mismatch."
            )

        if len(temporal_gradients) != len(
            trainable_parameters
        ):
            raise RuntimeError(
                "Temporal gradient tuple length mismatch."
            )

        m2_flat_parts = []
        temporal_flat_parts = []

        for (
            parameter,
            m2_gradient,
            temporal_gradient,
        ) in zip(
            trainable_parameters,
            m2_gradients,
            temporal_gradients,
        ):
            if m2_gradient is not None:
                if m2_gradient.shape != parameter.shape:
                    raise RuntimeError(
                        "M2 gradient shape mismatch."
                    )

                if not torch.isfinite(
                    m2_gradient
                ).all():
                    raise RuntimeError(
                        "Non-finite M2 gradient detected."
                    )

                if torch.any(
                    m2_gradient != 0
                ).item():
                    m2_nonzero_gradient_tensor_count += 1
                    m2_nonzero_coordinate_count += int(
                        torch.count_nonzero(
                            m2_gradient
                        ).item()
                    )

                m2_flat_parts.append(
                    m2_gradient.detach().reshape(-1)
                )
            else:
                m2_flat_parts.append(
                    torch.zeros(
                        parameter.numel(),
                        device=parameter.device,
                        dtype=parameter.dtype,
                    )
                )

            if temporal_gradient is not None:
                if temporal_gradient.shape != parameter.shape:
                    raise RuntimeError(
                        "Temporal gradient shape mismatch."
                    )

                if not torch.isfinite(
                    temporal_gradient
                ).all():
                    raise RuntimeError(
                        "Non-finite temporal gradient detected."
                    )

                if torch.any(
                    temporal_gradient != 0
                ).item():
                    temporal_nonzero_gradient_tensor_count += 1
                    temporal_nonzero_coordinate_count += int(
                        torch.count_nonzero(
                            temporal_gradient
                        ).item()
                    )

                temporal_flat_parts.append(
                    temporal_gradient.detach().reshape(-1)
                )
            else:
                temporal_flat_parts.append(
                    torch.zeros(
                        parameter.numel(),
                        device=parameter.device,
                        dtype=parameter.dtype,
                    )
                )

        m2_flat = torch.cat(m2_flat_parts)
        temporal_flat = torch.cat(
            temporal_flat_parts
        )

        if m2_flat.numel() != EXPECTED_TRAINABLE_PARAMS:
            raise RuntimeError(
                "Flattened M2 gradient coordinate count mismatch."
            )

        if (
            temporal_flat.numel()
            != EXPECTED_TRAINABLE_PARAMS
        ):
            raise RuntimeError(
                "Flattened temporal gradient coordinate count mismatch."
            )

        m2_norm_tensor = torch.linalg.vector_norm(
            m2_flat
        )
        temporal_norm_tensor = torch.linalg.vector_norm(
            temporal_flat
        )

        if (
            not torch.isfinite(m2_norm_tensor)
            or not torch.isfinite(
                temporal_norm_tensor
            )
        ):
            raise RuntimeError(
                "Non-finite M3 input gradient norm."
            )

        pre_dot_tensor = torch.dot(
            m2_flat,
            temporal_flat,
        )

        if not torch.isfinite(pre_dot_tensor):
            raise RuntimeError(
                "Non-finite M3 pre-projection dot product."
            )

        m2_norm_sq_tensor = torch.dot(
            m2_flat,
            m2_flat,
        )

        if not torch.isfinite(m2_norm_sq_tensor):
            raise RuntimeError(
                "Non-finite M3 M2 squared norm."
            )

        pre_projection_dot = float(
            pre_dot_tensor.item()
        )

        conflict_detected = (
            pre_projection_dot < 0.0
        )

        if float(m2_norm_sq_tensor.item()) == 0.0:
            projection_applied = False
            projected_temporal = torch.zeros_like(
                temporal_flat
            )
        elif conflict_detected:
            projection_applied = True
            projected_temporal = (
                temporal_flat
                - (
                    pre_dot_tensor
                    / m2_norm_sq_tensor
                )
                * m2_flat
            )
        else:
            projection_applied = False
            projected_temporal = temporal_flat.clone()

        if not torch.isfinite(
            projected_temporal
        ).all():
            raise RuntimeError(
                "Non-finite projected temporal gradient."
            )

        post_dot_tensor = torch.dot(
            m2_flat,
            projected_temporal,
        )

        projected_temporal_norm_tensor = (
            torch.linalg.vector_norm(
                projected_temporal
            )
        )

        if (
            not torch.isfinite(post_dot_tensor)
            or not torch.isfinite(
                projected_temporal_norm_tensor
            )
        ):
            raise RuntimeError(
                "Non-finite projected-gradient statistic."
            )

        post_projection_dot = float(
            post_dot_tensor.item()
        )
        projected_temporal_norm = float(
            projected_temporal_norm_tensor.item()
        )

        if projected_temporal_norm == 0.0:
            norm_bound_applied = False
            auxiliary = torch.zeros_like(
                projected_temporal
            )
        elif (
            projected_temporal_norm
            > float(m2_norm_tensor.item())
        ):
            norm_bound_applied = True
            auxiliary = (
                projected_temporal
                * (
                    m2_norm_tensor
                    / projected_temporal_norm_tensor
                )
            )
        else:
            norm_bound_applied = False
            auxiliary = projected_temporal.clone()

        if not torch.isfinite(auxiliary).all():
            raise RuntimeError(
                "Non-finite M3 auxiliary gradient."
            )

        auxiliary_norm_tensor = (
            torch.linalg.vector_norm(
                auxiliary
            )
        )
        auxiliary_dot_m2_tensor = torch.dot(
            m2_flat,
            auxiliary,
        )
        final_gradient = m2_flat + auxiliary
        final_gradient_norm_tensor = (
            torch.linalg.vector_norm(
                final_gradient
            )
        )

        if (
            not torch.isfinite(
                auxiliary_norm_tensor
            )
            or not torch.isfinite(
                auxiliary_dot_m2_tensor
            )
            or not torch.isfinite(
                final_gradient_norm_tensor
            )
            or not torch.isfinite(
                final_gradient
            ).all()
        ):
            raise RuntimeError(
                "Non-finite M3 final gradient statistic."
            )

        m2_gradient_norm = float(
            m2_norm_tensor.item()
        )
        temporal_gradient_norm = float(
            temporal_norm_tensor.item()
        )
        auxiliary_gradient_norm = float(
            auxiliary_norm_tensor.item()
        )
        auxiliary_dot_m2 = float(
            auxiliary_dot_m2_tensor.item()
        )
        final_gradient_norm = float(
            final_gradient_norm_tensor.item()
        )

        reconstructed_gradients = []
        reconstructed_parts = []
        offset = 0

        for parameter in trainable_parameters:
            next_offset = (
                offset + parameter.numel()
            )

            parameter_gradient = (
                final_gradient[
                    offset:next_offset
                ].reshape_as(parameter)
            )

            if (
                parameter_gradient.shape
                != parameter.shape
            ):
                raise RuntimeError(
                    "M3 reconstructed gradient shape mismatch."
                )

            if not torch.isfinite(
                parameter_gradient
            ).all():
                raise RuntimeError(
                    "Non-finite reconstructed M3 gradient."
                )

            reconstructed_gradients.append(
                parameter_gradient
            )
            reconstructed_parts.append(
                parameter_gradient.reshape(-1)
            )
            offset = next_offset

        if offset != EXPECTED_TRAINABLE_PARAMS:
            raise RuntimeError(
                "M3 reconstructed coordinate count mismatch."
            )

        reconstructed_flat = torch.cat(
            reconstructed_parts
        )

        if not torch.equal(
            reconstructed_flat,
            final_gradient,
        ):
            raise RuntimeError(
                "M3 global-to-parameter reconstruction failed."
            )

        # Verification tolerances only; they are not method
        # hyperparameters and never modify the gradient.
        dtype_eps = torch.finfo(m2_flat.dtype).eps

        dot_tolerance = float(
            (
                64.0
                * dtype_eps
                * torch.maximum(
                    m2_norm_tensor
                    * torch.linalg.vector_norm(
                        auxiliary
                    ),
                    torch.ones(
                        (),
                        device=m2_flat.device,
                        dtype=m2_flat.dtype,
                    ),
                )
            ).item()
        )

        norm_tolerance = float(
            (
                64.0
                * dtype_eps
                * torch.maximum(
                    m2_norm_tensor,
                    torch.ones(
                        (),
                        device=m2_flat.device,
                        dtype=m2_flat.dtype,
                    ),
                )
            ).item()
        )

        if auxiliary_dot_m2 < -dot_tolerance:
            raise RuntimeError(
                "M3 conflict-removal invariant failed."
            )

        if (
            auxiliary_gradient_norm
            > float(m2_norm_tensor.item())
            + norm_tolerance
        ):
            raise RuntimeError(
                "M3 auxiliary norm-bound invariant failed."
            )

        if not all(
            parameter.grad is None
            for parameter in trainable_parameters
        ):
            raise RuntimeError(
                "autograd.grad unexpectedly populated parameter.grad."
            )

        # Production bridge: assign the audited reconstructed global
        # gradient to the exact native trainable parameter objects that
        # the frozen Adam optimizer owns.
        for parameter, gradient in zip(
            trainable_parameters,
            reconstructed_gradients,
        ):
            parameter.grad = gradient.detach().clone()

    nonzero_gradient_names = []
    forbidden_gradient_names = []

    for name, parameter in student.named_parameters():
        if parameter.grad is None:
            continue

        if not torch.isfinite(
            parameter.grad
        ).all():
            raise RuntimeError(
                f"Non-finite parameter gradient: {name}"
            )

        if torch.any(
            parameter.grad != 0
        ).item():
            if name.startswith(
                TRAINABLE_PREFIX
            ):
                nonzero_gradient_names.append(
                    name
                )
            else:
                forbidden_gradient_names.append(
                    name
                )

    if len(nonzero_gradient_names) == 0:
        raise RuntimeError(
            "Accepted frame produced no useful cv3 gradient."
        )

    if forbidden_gradient_names:
        raise RuntimeError(
            "Forbidden gradient detected outside cv3: "
            f"{forbidden_gradient_names[:5]}"
        )

    optimizer.step()

    with torch.no_grad():
        teacher_parameters = dict(
            teacher.named_parameters()
        )

        student_parameters = dict(
            student.named_parameters()
        )

        if (
            teacher_parameters.keys()
            != student_parameters.keys()
        ):
            raise RuntimeError(
                "Teacher/student parameter-name mismatch."
            )

        for name in teacher_parameters:
            teacher_parameters[name].lerp_(
                student_parameters[name],
                1.0 - EMA_ALPHA,
            )

    result.update(
        {
            "optimizer_step":
                True,

            "ema_update":
                True,

            # Keep inherited key semantics for M2 accounting.
            "loss":
                float(
                    m2_loss.detach().item()
                ),

            "m2_loss":
                float(
                    m2_loss.detach().item()
                ),

            "temporal_loss":
                (
                    float(
                        temporal_loss.detach().item()
                    )
                    if temporal_loss is not None
                    else None
                ),

            "student_factor":
                float(student_factor),

            "temporal_objective_active":
                temporal_loss is not None,

            "projection_applied":
                bool(projection_applied),

            "norm_bound_applied":
                bool(norm_bound_applied),

            "m2_gradient_norm":
                m2_gradient_norm,

            "temporal_gradient_norm":
                temporal_gradient_norm,

            "pre_projection_dot":
                pre_projection_dot,

            "post_projection_dot":
                post_projection_dot,

            "projected_temporal_norm":
                projected_temporal_norm,

            "auxiliary_gradient_norm":
                auxiliary_gradient_norm,

            "auxiliary_dot_m2":
                auxiliary_dot_m2,

            "final_gradient_norm":
                final_gradient_norm,

            "m2_nonzero_gradient_tensor_count":
                m2_nonzero_gradient_tensor_count,

            "temporal_nonzero_gradient_tensor_count":
                temporal_nonzero_gradient_tensor_count,

            "m2_nonzero_coordinate_count":
                m2_nonzero_coordinate_count,

            "temporal_nonzero_coordinate_count":
                temporal_nonzero_coordinate_count,

            "nonzero_gradient_tensor_count":
                len(nonzero_gradient_names),

            "forbidden_gradient_tensor_count":
                len(forbidden_gradient_names),
        }
    )

    return result
'''

new_text = (
    text[:start]
    + replacement
    + text[end:]
)

TARGET.write_text(
    new_text,
    encoding="utf-8",
    newline="\n",
)

print("M3_ADAPTATION_TRANSFORM_CREATED=PASS")
print(f"TARGET={TARGET}")
print(
    "PRE_ADAPTATION_SHA256="
    + EXPECTED_PRE_ADAPTATION_SHA256
)
