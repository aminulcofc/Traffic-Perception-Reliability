import math

"""
EXP-039 isolated adaptation-result and runtime-abort contract.

This pure draft does not execute adaptation, catch live runtime
exceptions, discard files, or enable the experiment runner.
"""


class SequenceAbortRequired(RuntimeError):
    """The entire sequence must be discarded and restarted."""


def validate_adaptation_result(*, scheduled, result):
    if type(scheduled) is not bool:
        raise SequenceAbortRequired(
            "Scheduled membership must be boolean."
        )

    if type(result) is not dict:
        raise SequenceAbortRequired(
            "Adaptation did not return a result dictionary."
        )

    optimizer_step = result.get("optimizer_step")
    ema_update = result.get("ema_update")
    loss = result.get("loss")

    if (
        type(optimizer_step) is not bool
        or type(ema_update) is not bool
    ):
        raise SequenceAbortRequired(
            "Invalid adaptation update indicators."
        )

    if not isinstance(result.get("current_memory"), dict):
        raise SequenceAbortRequired(
            "Temporal observation memory is missing."
        )

    if scheduled:
        valid = (
            optimizer_step is True
            and ema_update is True
            and type(loss) in (int, float)
            and math.isfinite(loss)
        )
    else:
        valid = (
            optimizer_step is False
            and ema_update is False
            and loss is None
        )

    if not valid:
        raise SequenceAbortRequired(
            "Adaptation result violates scheduled-update policy."
        )

    return {
        "scheduled": scheduled,
        "optimizer_step_completed": optimizer_step,
        "ema_update_completed": ema_update,
        "memory_available": True,
        "requires_sequence_abort": False,
        "safe_to_resume_in_place": False,
    }


def abort_on_adaptation_exception(exception):
    if not isinstance(exception, BaseException):
        raise TypeError(
            "Expected an exception instance."
        )

    raise SequenceAbortRequired(
        "EXP-039 adaptation failed; discard provisional "
        "sequence outputs and prohibit in-place resumption."
    ) from exception
