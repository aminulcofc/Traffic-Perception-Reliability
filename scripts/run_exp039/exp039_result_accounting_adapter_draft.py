"""
EXP-039 draft-only adaptation-result accounting adapter.

Converts an already validated adaptation result into chronological
accounting observations. Does not execute adaptation.
"""

import math


def derive_frame_observations(*, scheduled, result, validation):
    if type(scheduled) is not bool:
        raise TypeError("Scheduled membership must be boolean.")

    if type(result) is not dict or type(validation) is not dict:
        raise TypeError("Invalid adaptation result or validation.")

    if validation.get("requires_sequence_abort") is not False:
        raise ValueError("Adaptation result is not cleared for accounting.")

    if validation.get("scheduled") is not scheduled:
        raise ValueError("Validated schedule membership mismatch.")

    optimizer = result.get("optimizer_step")
    ema = result.get("ema_update")
    accepted = result.get("accepted")
    temporal = result.get("temporal_objective_active")
    loss = result.get("loss")
    temporal_loss = result.get("temporal_loss")
    memory = result.get("current_memory")

    for name, value in (
        ("optimizer_step", optimizer),
        ("ema_update", ema),
        ("accepted", accepted),
        ("temporal_objective_active", temporal),
    ):
        if type(value) is not bool:
            raise ValueError(f"Invalid boolean result field: {name}")

    if type(memory) is not dict:
        raise ValueError("Missing current-frame temporal memory.")

    if result.get("current_memory_count") != len(memory):
        raise ValueError("Temporal memory count mismatch.")

    pair_count = result.get("strict_t1_pair_count")

    if type(pair_count) is not int or pair_count < 0:
        raise ValueError("Invalid strict t-1 pair count.")

    if optimizer is not scheduled or ema is not scheduled:
        raise ValueError("Parameter updates violate frozen schedule.")

    if scheduled:
        if type(loss) not in (int, float) or not math.isfinite(loss):
            raise ValueError("Missing or non-finite scheduled loss.")
    elif loss is not None:
        raise ValueError("Unscheduled frame returned adaptation loss.")

    if temporal:
        if not scheduled or pair_count == 0:
            raise ValueError("Invalid temporal-objective activation.")

        if (
            type(temporal_loss) not in (int, float)
            or not math.isfinite(temporal_loss)
        ):
            raise ValueError("Missing or non-finite temporal loss.")

    elif temporal_loss is not None:
        raise ValueError("Inactive temporal objective returned a loss.")

    if scheduled and (temporal is not (pair_count > 0)):
        raise ValueError("Strict t-1 pairing and temporal activation differ.")

    if not scheduled and temporal:
        raise ValueError("Unscheduled temporal objective activation.")

    return {
        "scheduled": scheduled,
        "reliability_accepted": accepted,
        "optimizer_stepped": optimizer,
        "ema_updated": ema,
        "adaptation_loss_recorded": loss is not None,
        "memory_refreshed": True,
        "temporal_active": temporal,
        "temporal_loss_recorded": temporal_loss is not None,
    }
