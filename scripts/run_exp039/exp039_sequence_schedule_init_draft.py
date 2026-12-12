"""
EXP-039 isolated sequence-schedule initialization.

Pure schedule preparation only. No model loading, adaptation,
tracking, evaluation or experiment execution.
"""

def prepare_sequence_schedule(
    schedule,
    sequence_name,
    chronological_frame_count,
    scheduled_frame_set,
):
    """Validate one sequence and return its frozen scheduled indices."""

    entries = [
        entry
        for entry in schedule["sequences"]
        if entry["sequence_name"] == sequence_name
    ]

    if len(entries) != 1:
        raise ValueError(
            "Expected exactly one matching schedule sequence."
        )

    entry = entries[0]

    expected_frames = int(entry["frame_count"])
    expected_updates = int(entry["historical_update_budget"])

    if chronological_frame_count != expected_frames:
        raise ValueError(
            "Chronological image count differs from frozen schedule."
        )

    selected = scheduled_frame_set(schedule, sequence_name)

    if len(selected) != expected_updates:
        raise ValueError(
            "Selected-frame count differs from frozen update budget."
        )

    if any(
        not isinstance(index, int)
        or index < 0
        or index >= expected_frames
        for index in selected
    ):
        raise ValueError("Invalid scheduled frame index.")

    return {
        "sequence_name": sequence_name,
        "frame_count": expected_frames,
        "historical_update_budget": expected_updates,
        "scheduled_frames": frozenset(selected),
    }
