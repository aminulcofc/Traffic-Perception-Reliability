"""
EXP-039 pure chronological frame-accounting contract.

This module processes synthetic accounting observations only.
It never invokes a model, optimizer, EMA update or adaptation.
"""

def new_frame_counters():
    return {
        "chronological_frames": 0,
        "scheduled_memberships": 0,
        "optimizer_steps": 0,
        "ema_updates": 0,
        "adaptation_loss_count": 0,
        "reliability_evaluated_frames": 0,
        "reliability_accepted_frames": 0,
        "reliability_rejected_frames": 0,
        "temporal_memory_refresh_frames": 0,
        "temporal_active_updates": 0,
        "temporal_loss_count": 0,
    }


def record_frame(
    counters,
    *,
    scheduled,
    reliability_accepted,
    optimizer_stepped,
    ema_updated,
    adaptation_loss_recorded,
    memory_refreshed,
    temporal_active,
    temporal_loss_recorded,
):
    """Return updated counters after validating one frame observation."""

    flags = {
        "scheduled": scheduled,
        "reliability_accepted": reliability_accepted,
        "optimizer_stepped": optimizer_stepped,
        "ema_updated": ema_updated,
        "adaptation_loss_recorded": adaptation_loss_recorded,
        "memory_refreshed": memory_refreshed,
        "temporal_active": temporal_active,
        "temporal_loss_recorded": temporal_loss_recorded,
    }

    if any(type(value) is not bool for value in flags.values()):
        raise ValueError("All frame observations must be boolean.")

    if not memory_refreshed:
        raise ValueError("Temporal memory must refresh on every frame.")

    if (
        optimizer_stepped != scheduled
        or ema_updated != scheduled
        or adaptation_loss_recorded != scheduled
    ):
        raise ValueError("Update events must match scheduled membership.")

    if temporal_active and not scheduled:
        raise ValueError("Temporal objective active on unscheduled frame.")

    if temporal_loss_recorded != temporal_active:
        raise ValueError("Temporal loss accounting mismatch.")

    result = dict(counters)
    result["chronological_frames"] += 1
    result["scheduled_memberships"] += int(scheduled)
    result["optimizer_steps"] += int(optimizer_stepped)
    result["ema_updates"] += int(ema_updated)
    result["adaptation_loss_count"] += int(adaptation_loss_recorded)
    result["reliability_evaluated_frames"] += 1
    result["reliability_accepted_frames"] += int(reliability_accepted)
    result["reliability_rejected_frames"] += int(
        not reliability_accepted
    )
    result["temporal_memory_refresh_frames"] += int(memory_refreshed)
    result["temporal_active_updates"] += int(temporal_active)
    result["temporal_loss_count"] += int(temporal_loss_recorded)

    return result
