"""
EXP-039 isolated scheduled-adaptation adapter.

Draft only. This module does not execute adaptation by itself.
The caller must provide the verified adaptation callable.
"""

def invoke_scheduled_adaptation(
    *,
    prepared,
    ordinal,
    adaptation_callable,
    adaptation_kwargs,
    validate_result,
    abort_on_exception,
):
    """
    Derive update membership exclusively from frozen preparation.

    Any exception during adaptation or result validation requires
    whole-sequence abortion. Never resume the sequence in place.
    """
    if type(prepared) is not dict:
        raise TypeError("Invalid prepared sequence.")

    frame_count = prepared["frame_count"]
    scheduled_frames = prepared["scheduled_frames"]

    if type(frame_count) is not int or frame_count < 1:
        raise ValueError("Invalid chronological frame count.")

    if type(ordinal) is not int or not 0 <= ordinal < frame_count:
        raise ValueError("Invalid chronological frame ordinal.")

    if type(scheduled_frames) is not frozenset:
        raise TypeError("Expected frozen scheduled-frame membership.")

    if not callable(adaptation_callable):
        raise TypeError("Invalid adaptation callable.")

    if type(adaptation_kwargs) is not dict:
        raise TypeError("Invalid adaptation arguments.")

    if not callable(validate_result) or not callable(abort_on_exception):
        raise TypeError("Invalid runtime validation callbacks.")

    if (
        "scheduled_for_update" in adaptation_kwargs
        or "sequence_local_ordinal" in adaptation_kwargs
    ):
        raise ValueError(
            "Schedule and ordinal must be controlled by the adapter."
        )

    scheduled = ordinal in scheduled_frames

    try:
        result = adaptation_callable(
            **adaptation_kwargs,
            sequence_local_ordinal=ordinal,
            scheduled_for_update=scheduled,
        )

        validated = validate_result(
            scheduled=scheduled,
            result=result,
        )

    except Exception as exc:
        abort_on_exception(exc)

        raise RuntimeError(
            "Abort callback returned unexpectedly."
        ) from exc

    return {
        "ordinal": ordinal,
        "scheduled": scheduled,
        "result": result,
        "validation": validated,
    }
