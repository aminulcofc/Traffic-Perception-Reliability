"""
EXP-039 sequence failure-handling contract.

Pure validation only. No adaptation, checkpoint restoration,
filesystem cleanup or experiment execution is implemented here.
"""


def classify_sequence_outcome(
    *,
    exception_occurred,
    optimizer_step_started,
    ema_update_completed,
    accounting_valid,
):
    """Classify a sequence outcome conservatively."""

    flags = (
        exception_occurred,
        optimizer_step_started,
        ema_update_completed,
        accounting_valid,
    )

    if any(type(value) is not bool for value in flags):
        raise ValueError("All outcome indicators must be boolean.")

    if ema_update_completed and not optimizer_step_started:
        raise ValueError(
            "EMA completion cannot precede an optimizer step."
        )

    partial_update_risk = (
        optimizer_step_started
        and not ema_update_completed
    )

    complete = (
        not exception_occurred
        and not partial_update_risk
        and accounting_valid
    )

    if exception_occurred:
        status = "FAILED_EXCEPTION"
    elif partial_update_risk:
        status = "FAILED_PARTIAL_UPDATE_RISK"
    elif not accounting_valid:
        status = "FAILED_ACCOUNTING"
    else:
        status = "COMPLETE"

    return {
        "status": status,
        "complete": complete,
        "evaluation_eligible": complete,
        "partial_update_risk": partial_update_risk,
        "requires_sequence_abort": not complete,
        "safe_to_resume_in_place": False,
    }
