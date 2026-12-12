"""
EXP-039 pure sequence-completion contract.

No adaptation, evaluation, checkpoint modification, filesystem
cleanup, or experimental execution.
"""

def new_completion_state():
    return {
        "next_ordinal": 0,
        "completed_frames": 0,
        "failed": False,
    }


def record_completed_frame(state, *, ordinal, frame_outcome):
    if state["failed"]:
        raise ValueError("Cannot continue a failed sequence.")

    if type(ordinal) is not int or ordinal < 0:
        raise ValueError("Invalid chronological frame ordinal.")

    if ordinal != state["next_ordinal"]:
        raise ValueError(
            "Missing, repeated, or out-of-order frame."
        )

    if type(frame_outcome) is not dict:
        raise ValueError("Invalid frame outcome.")

    if (
        frame_outcome.get("complete") is not True
        or frame_outcome.get("requires_sequence_abort") is not False
    ):
        raise ValueError("Failed frame cannot be committed.")

    return {
        "next_ordinal": ordinal + 1,
        "completed_frames": state["completed_frames"] + 1,
        "failed": False,
    }


def validate_sequence_completion(
    *,
    state,
    prepared,
    accounting_result,
    exception_occurred,
):
    if type(exception_occurred) is not bool:
        raise ValueError("Exception indicator must be boolean.")

    n = prepared["frame_count"]
    k = prepared["historical_update_budget"]

    if type(n) is not int or n < 1:
        raise ValueError("Invalid expected frame count.")

    if type(k) is not int or not 0 <= k <= n:
        raise ValueError("Invalid scheduled update budget.")

    if exception_occurred or state["failed"]:
        raise ValueError("Sequence has failed.")

    if (
        state["completed_frames"] != n
        or state["next_ordinal"] != n
    ):
        raise ValueError("Chronological sequence incomplete.")

    if (
        accounting_result.get("accounting_valid") is not True
        or accounting_result.get("frame_count") != n
        or accounting_result.get("scheduled_update_budget") != k
    ):
        raise ValueError("Final sequence accounting invalid.")

    return {
        "status": "COMPLETE",
        "frame_count": n,
        "scheduled_update_budget": k,
        "evaluation_eligible": True,
        "safe_to_resume_in_place": False,
    }
