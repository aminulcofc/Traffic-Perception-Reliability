"""
EXP-039 draft-only chronological temporal-memory handoff contract.

No adaptation, tracking, evaluation, or experiment execution.
"""


def new_sequence_memory_state():
    return {
        "next_ordinal": 0,
        "previous_memory": {},
    }


def commit_successful_frame_memory(
    *,
    state,
    ordinal,
    adaptation_result,
    validation,
    frame_outcome,
):
    if type(state) is not dict:
        raise TypeError("Invalid sequence memory state.")

    if type(ordinal) is not int or ordinal < 0:
        raise ValueError("Invalid frame ordinal.")

    if ordinal != state.get("next_ordinal"):
        raise ValueError("Nonchronological memory handoff.")

    previous = state.get("previous_memory")

    if type(previous) is not dict:
        raise TypeError("Invalid previous temporal memory.")

    if type(adaptation_result) is not dict:
        raise TypeError("Invalid adaptation result.")

    if type(validation) is not dict:
        raise TypeError("Missing adaptation validation.")

    if validation.get("requires_sequence_abort") is not False:
        raise ValueError("Adaptation was not validated.")

    if type(frame_outcome) is not dict:
        raise TypeError("Missing frame outcome.")

    if (
        frame_outcome.get("complete") is not True
        or frame_outcome.get("requires_sequence_abort") is not False
    ):
        raise ValueError("Failed frame cannot transfer memory.")

    current = adaptation_result.get("current_memory")

    if type(current) is not dict:
        raise TypeError("Invalid current temporal memory.")

    if adaptation_result.get("current_memory_count") != len(current):
        raise ValueError("Current temporal-memory count mismatch.")

    expected_pairs = len(previous.keys() & current.keys())

    if (
        type(adaptation_result.get("strict_t1_pair_count")) is not int
        or adaptation_result["strict_t1_pair_count"] != expected_pairs
    ):
        raise ValueError("Strict temporal-pair count mismatch.")

    return {
        "next_ordinal": ordinal + 1,
        "previous_memory": current,
    }
