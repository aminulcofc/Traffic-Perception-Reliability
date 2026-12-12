"""
EXP-039 per-frame failure-handling contract.

Pure validation only. Does not execute adaptation, restore
checkpoints, modify experiment outputs or authorize execution.
"""

def classify_frame_outcome(
    *,
    scheduled,
    optimizer_step_started,
    optimizer_step_completed,
    ema_update_started,
    ema_update_completed,
    memory_refreshed,
    exception_occurred,
):
    flags = (
        scheduled,
        optimizer_step_started,
        optimizer_step_completed,
        ema_update_started,
        ema_update_completed,
        memory_refreshed,
        exception_occurred,
    )

    if any(type(value) is not bool for value in flags):
        raise ValueError("Every frame indicator must be boolean.")

    if optimizer_step_completed and not optimizer_step_started:
        raise ValueError(
            "Optimizer completion requires optimizer start."
        )

    if ema_update_completed and not ema_update_started:
        raise ValueError(
            "EMA completion requires EMA start."
        )

    if ema_update_started and not optimizer_step_completed:
        raise ValueError(
            "EMA cannot start before optimizer completion."
        )

    if not scheduled and (
        optimizer_step_started or ema_update_started
    ):
        raise ValueError(
            "An unscheduled frame cannot perform parameter updates."
        )

    partial_update_risk = (
        optimizer_step_started and not optimizer_step_completed
    ) or (
        optimizer_step_completed and not ema_update_completed
    ) or (
        ema_update_started and not ema_update_completed
    )

    if exception_occurred:
        status = "FAILED_EXCEPTION"
    elif partial_update_risk:
        status = "FAILED_PARTIAL_UPDATE_RISK"
    elif not memory_refreshed:
        status = "FAILED_MEMORY_REFRESH"
    elif scheduled and not optimizer_step_started:
        status = "FAILED_MISSING_SCHEDULED_UPDATE"
    else:
        status = "COMPLETE"

    complete = status == "COMPLETE"

    return {
        "status": status,
        "complete": complete,
        "evaluation_eligible": complete,
        "partial_update_risk": partial_update_risk,
        "requires_sequence_abort": not complete,
        "safe_to_resume_in_place": False,
    }
