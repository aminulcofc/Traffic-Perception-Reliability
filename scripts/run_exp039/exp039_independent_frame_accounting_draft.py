
"""EXP-039 independent adaptation-call accounting. DRAFT ONLY.

Records successful adaptation-function returns independently of the
integrated runner's aggregate summary. Does not independently instrument
optimizer.step() or EMA parameter writes.
"""

def new_observer(prepared):
    scheduled = frozenset(prepared["scheduled_frames"])
    n = prepared["frame_count"]
    k = prepared["historical_update_budget"]

    if (
        type(n) is not int or n < 1
        or type(k) is not int or k < 0
        or len(scheduled) != k
        or any(type(i) is not int or i < 0 or i >= n
               for i in scheduled)
    ):
        raise ValueError("Invalid prepared schedule.")

    return {
        "n": n,
        "k": k,
        "scheduled": scheduled,
        "events": [],
    }


def observe_call(observer, original, *args, **kwargs):
    """Record only successful calls; propagate all exceptions."""
    if args:
        raise TypeError("Observer requires keyword adaptation arguments.")

    ordinal = kwargs["sequence_local_ordinal"]
    scheduled = kwargs["scheduled_for_update"]

    if type(ordinal) is not int:
        raise TypeError("Invalid chronological ordinal.")

    expected_ordinal = len(observer["events"])

    if ordinal != expected_ordinal:
        raise RuntimeError("Chronological adaptation-call mismatch.")

    if ordinal >= observer["n"]:
        raise RuntimeError("Unexpected additional frame.")

    expected_scheduled = ordinal in observer["scheduled"]

    if type(scheduled) is not bool or scheduled != expected_scheduled:
        raise RuntimeError("Schedule membership mismatch.")

    result = original(**kwargs)

    if type(result) is not dict:
        raise RuntimeError("Invalid adaptation result.")

    required_booleans = (
        "accepted",
        "optimizer_step",
        "ema_update",
        "temporal_objective_active",
    )

    if any(type(result.get(key)) is not bool
           for key in required_booleans):
        raise RuntimeError("Invalid adaptation boolean.")

    if (
        result["optimizer_step"] != expected_scheduled
        or result["ema_update"] != expected_scheduled
        or (result["loss"] is not None) != expected_scheduled
    ):
        raise RuntimeError("Scheduled adaptation outcome mismatch.")

    pair_count = result.get("strict_t1_pair_count")

    if type(pair_count) is not int or pair_count < 0:
        raise RuntimeError("Invalid temporal pair count.")

    expected_temporal = expected_scheduled and pair_count > 0

    if result["temporal_objective_active"] != expected_temporal:
        raise RuntimeError("Temporal activation mismatch.")

    if (
        (result["temporal_loss"] is not None)
        != expected_temporal
    ):
        raise RuntimeError("Temporal loss mismatch.")

    if not isinstance(result.get("current_memory"), dict):
        raise RuntimeError("Missing temporal observation memory.")

    if result.get("reliability") is None:
        raise RuntimeError("Missing reliability observation.")

    observer["events"].append({
        "ordinal": ordinal,
        "scheduled": expected_scheduled,
        "accepted": result["accepted"],
        "optimizer_step": result["optimizer_step"],
        "ema_update": result["ema_update"],
        "loss_recorded": result["loss"] is not None,
        "memory_refreshed": True,
        "temporal_active": result["temporal_objective_active"],
        "temporal_loss_recorded":
            result["temporal_loss"] is not None,
    })

    return result


def independent_counters(observer):
    events = observer["events"]

    if len(events) != observer["n"]:
        raise RuntimeError("Incomplete chronological sequence.")

    def count(key):
        return sum(int(event[key]) for event in events)

    return {
        "chronological_frames": len(events),
        "scheduled_memberships": count("scheduled"),
        "optimizer_steps": count("optimizer_step"),
        "ema_updates": count("ema_update"),
        "adaptation_loss_count": count("loss_recorded"),
        "reliability_evaluated_frames": len(events),
        "reliability_accepted_frames": count("accepted"),
        "reliability_rejected_frames":
            len(events) - count("accepted"),
        "temporal_memory_refresh_frames":
            count("memory_refreshed"),
        "temporal_active_updates": count("temporal_active"),
        "temporal_loss_count": count("temporal_loss_recorded"),
    }


def compare_runner_summary(observer, summary):
    independent = independent_counters(observer)
    adaptation = summary["adaptation"]

    reported = {
        "chronological_frames":
            summary["chronological_image_frames"],
        "scheduled_memberships":
            adaptation["scheduled_update_budget"],
        "optimizer_steps": adaptation["optimizer_steps"],
        "ema_updates": adaptation["ema_updates"],
        "adaptation_loss_count":
            adaptation["adaptation_loss_count"],
        "reliability_evaluated_frames":
            adaptation["reliability_evaluated_frames"],
        "reliability_accepted_frames":
            adaptation["accepted_frames"],
        "reliability_rejected_frames":
            adaptation["rejected_frames"],
        "temporal_memory_refresh_frames":
            adaptation["temporal_memory_refresh_frames"],
        "temporal_active_updates":
            adaptation["temporal_active_updates"],
        "temporal_loss_count":
            adaptation["temporal_loss_count"],
    }

    differences = {
        key: (independent[key], reported[key])
        for key in independent
        if independent[key] != reported[key]
    }

    if differences:
        raise RuntimeError(
            "Independent accounting mismatch: "
            + repr(differences)
        )

    return independent


def run_sequence_exp039(*args, **kwargs):
    raise NotImplementedError("EXP-039 real execution disabled.")


def run_full_exp039(*args, **kwargs):
    raise NotImplementedError("EXP-039 real execution disabled.")
