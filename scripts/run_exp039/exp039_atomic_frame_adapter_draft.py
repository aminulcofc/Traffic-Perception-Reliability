"""
EXP-039 draft-only atomic chronological frame adapter.

All returned accounting and memory state is provisional until
every frame-level validation succeeds.

The caller must discard the entire sequence's provisional
outputs following any exception. This adapter does not
provide filesystem transactions or model-state rollback.
"""


def process_validated_frame(
    *,
    prepared,
    ordinal,
    invocation,
    counters,
    completion_state,
    memory_state,
    derive_observations,
    classify_frame,
    commit_memory,
    record_frame,
    record_completion,
    abort_on_exception,
):
    if not callable(abort_on_exception):
        raise TypeError("Missing sequence-abort callback.")

    try:
        if type(prepared) is not dict:
            raise TypeError("Invalid prepared sequence.")

        if type(ordinal) is not int:
            raise TypeError("Invalid frame ordinal.")

        if type(invocation) is not dict:
            raise TypeError("Invalid adaptation invocation.")

        if type(counters) is not dict:
            raise TypeError("Invalid frame counters.")

        if type(completion_state) is not dict:
            raise TypeError("Invalid completion state.")

        if type(memory_state) is not dict:
            raise TypeError("Invalid temporal-memory state.")

        callbacks = (
            derive_observations,
            classify_frame,
            commit_memory,
            record_frame,
            record_completion,
        )

        if not all(callable(callback) for callback in callbacks):
            raise TypeError("Missing frame-processing callback.")

        frame_count = prepared.get("frame_count")
        scheduled_frames = prepared.get("scheduled_frames")

        if (
            type(frame_count) is not int
            or frame_count < 1
            or type(scheduled_frames) is not frozenset
        ):
            raise ValueError("Invalid prepared schedule.")

        if not 0 <= ordinal < frame_count:
            raise ValueError("Frame ordinal out of range.")

        scheduled = ordinal in scheduled_frames

        if invocation.get("ordinal") != ordinal:
            raise ValueError("Adaptation ordinal mismatch.")

        if invocation.get("scheduled") is not scheduled:
            raise ValueError("Adaptation schedule mismatch.")

        result = invocation.get("result")
        validation = invocation.get("validation")

        if type(result) is not dict or type(validation) is not dict:
            raise TypeError("Missing validated adaptation result.")

        observations = derive_observations(
            scheduled=scheduled,
            result=result,
            validation=validation,
        )

        outcome = classify_frame(
            scheduled=scheduled,
            optimizer_step_started=result["optimizer_step"],
            optimizer_step_completed=result["optimizer_step"],
            ema_update_started=result["ema_update"],
            ema_update_completed=result["ema_update"],
            memory_refreshed=observations["memory_refreshed"],
            exception_occurred=False,
        )

        if (
            outcome.get("complete") is not True
            or outcome.get("requires_sequence_abort") is not False
        ):
            raise ValueError("Incomplete frame outcome.")

        next_memory = commit_memory(
            state=memory_state,
            ordinal=ordinal,
            adaptation_result=result,
            validation=validation,
            frame_outcome=outcome,
        )

        next_counters = record_frame(
            counters,
            **observations,
        )

        next_completion = record_completion(
            completion_state,
            ordinal=ordinal,
            frame_outcome=outcome,
        )

        return {
            "memory_state": next_memory,
            "counters": next_counters,
            "completion_state": next_completion,
            "frame_outcome": outcome,
        }

    except Exception as exc:
        abort_on_exception(exc)
        raise RuntimeError(
            "Sequence-abort callback returned unexpectedly."
        ) from exc
