"""
EXP-039 pure sequence-accounting validation.

No model, optimizer, EMA or adaptation operations are performed.
"""

REQUIRED_COUNTERS = (
    "chronological_frames",
    "scheduled_memberships",
    "optimizer_steps",
    "ema_updates",
    "adaptation_loss_count",
    "reliability_evaluated_frames",
    "reliability_accepted_frames",
    "reliability_rejected_frames",
    "temporal_memory_refresh_frames",
    "temporal_active_updates",
    "temporal_loss_count",
)

def validate_sequence_accounting(prepared, counters):
    """Validate independently recorded EXP-039 sequence counters."""

    n = prepared["frame_count"]
    k = prepared["historical_update_budget"]

    for name in REQUIRED_COUNTERS:
        if name not in counters:
            raise ValueError(f"Missing counter: {name}")

        value = counters[name]

        if type(value) is not int or value < 0:
            raise ValueError(f"Invalid counter: {name}")

    expected = {
        "chronological_frames": n,
        "scheduled_memberships": k,
        "optimizer_steps": k,
        "ema_updates": k,
        "adaptation_loss_count": k,
        "reliability_evaluated_frames": n,
        "temporal_memory_refresh_frames": n,
    }

    for name, value in expected.items():
        if counters[name] != value:
            raise ValueError(
                f"{name}: expected {value}, got {counters[name]}"
            )

    diagnostic_total = (
        counters["reliability_accepted_frames"]
        + counters["reliability_rejected_frames"]
    )

    if diagnostic_total != n:
        raise ValueError("Reliability diagnostic count mismatch.")

    if counters["temporal_active_updates"] > k:
        raise ValueError("Temporal updates exceed scheduled budget.")

    if (
        counters["temporal_loss_count"]
        != counters["temporal_active_updates"]
    ):
        raise ValueError("Temporal loss count mismatch.")

    return {
        "frame_count": n,
        "scheduled_update_budget": k,
        "accounting_valid": True,
    }
