"""EXP-039 deterministic schedule generator.

PREPARATION ONLY: Does not load models or execute adaptation.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

BUDGET_PATH = Path(
    "experiments/milestone_3A_ctta/development/"
    "EXP-039_PREP_reliability_reconstruction/sequence_validation.csv"
)

EXPECTED_BUDGET_SHA256 = (
    "DF380D977EDDE8219613FDBB02EA222C4FBC6665AFD8DC162A59678503D12CBF"
)

SEEDS = (42, 43, 44)
EXPECTED_SEQUENCES = 60
EXPECTED_FRAMES = 83791
EXPECTED_UPDATES = 50683


def load_verified_budgets():
    actual_hash = hashlib.sha256(
        BUDGET_PATH.read_bytes()
    ).hexdigest().upper()

    if actual_hash != EXPECTED_BUDGET_SHA256:
        raise ValueError("Historical budget-file hash mismatch")

    with BUDGET_PATH.open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        records = list(csv.DictReader(handle))

    records.sort(key=lambda row: row["sequence_name"])

    names = [row["sequence_name"] for row in records]
    frames = [int(row["frames"]) for row in records]
    budgets = [
        int(row["historical_accepted"]) for row in records
    ]

    assert len(records) == EXPECTED_SEQUENCES
    assert len(set(names)) == EXPECTED_SEQUENCES
    assert sum(frames) == EXPECTED_FRAMES
    assert sum(budgets) == EXPECTED_UPDATES

    for row, n, k in zip(records, frames, budgets):
        assert row["counts_match"] == "True"
        assert k == int(row["reconstructed_accepted"])
        assert 0 <= k <= n

    return [
        (name, n, k)
        for name, n, k in zip(names, frames, budgets)
    ]


def allocate_stratum_budgets(n, k):
    """Allocate K updates across chronological strata."""
    if not isinstance(n, int) or not isinstance(k, int):
        raise TypeError("Frame count and budget must be integers")
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("Require N > 0 and 0 <= K <= N")

    strata = np.array_split(np.arange(n), min(10, n))
    sizes = [len(stratum) for stratum in strata]

    # Integer arithmetic avoids floating-point tie ambiguity.
    base = [(k * size) // n for size in sizes]
    remainders = [(k * size) % n for size in sizes]
    remaining = k - sum(base)

    priority = sorted(
        range(len(strata)),
        key=lambda i: (-remainders[i], i)
    )

    for i in priority[:remaining]:
        base[i] += 1

    assert sum(base) == k
    assert all(0 <= count <= size
               for count, size in zip(base, sizes))

    return strata, base


def generate_seed_schedule(records, seed):
    """Generate one deterministic, time-stratified control schedule."""
    if seed not in SEEDS:
        raise ValueError("Unapproved schedule seed")

    names = [name for name, _, _ in records]
    if names != sorted(names) or len(names) != len(set(names)):
        raise ValueError("Records must have unique, sorted sequence names")

    rng = np.random.Generator(np.random.PCG64(seed))
    schedule = {}

    for name, n, k in records:
        strata, allocations = allocate_stratum_budgets(n, k)
        selected = []

        for stratum, count in zip(strata, allocations):
            if count == 0:
                continue

            sampled = rng.choice(
                stratum,
                size=count,
                replace=False
            )
            selected.extend(int(index) for index in sampled)

        selected.sort()

        assert len(selected) == k
        assert len(set(selected)) == k
        assert all(0 <= index < n for index in selected)

        schedule[name] = selected

    return schedule


def build_schedule_artifact(records, seed):
    """Construct an auditable schedule artifact without writing files."""
    selected_by_sequence = generate_seed_schedule(records, seed)

    sequences = []

    for name, n, k in records:
        strata, allocations = allocate_stratum_budgets(n, k)

        strata_metadata = []

        for stratum, allocation in zip(strata, allocations):
            strata_metadata.append({
                "start_index": int(stratum[0]),
                "end_index_exclusive": int(stratum[-1]) + 1,
                "frame_count": len(stratum),
                "allocated_updates": allocation,
            })

        sequences.append({
            "sequence_name": name,
            "frame_count": n,
            "historical_update_budget": k,
            "strata": strata_metadata,
            "selected_frame_indices": selected_by_sequence[name],
        })

    artifact = {
        "experiment": "EXP-039",
        "status": "PREPARATION_ONLY",
        "indexing": "zero_based",
        "seed": seed,
        "rng": "numpy.random.Generator(PCG64)",
        "numpy_version": np.__version__,
        "budget_csv_sha256": EXPECTED_BUDGET_SHA256,
        "sequence_order": "ascending_sequence_name",
        "stratum_order": "ascending_chronological",
        "total_sequences": len(records),
        "total_frames": sum(n for _, n, _ in records),
        "total_scheduled_updates": sum(k for _, _, k in records),
        "sequences": sequences,
    }

    return artifact


def serialize_schedule_artifact(artifact):
    """Return deterministic UTF-8 JSON bytes."""
    return (
        json.dumps(
            artifact,
            sort_keys=True,
            indent=2,
            ensure_ascii=True,
            allow_nan=False,
        ) + "\n"
    ).encode("utf-8")


if __name__ == "__main__":
    budgets = load_verified_budgets()
    print("VERIFIED_SEQUENCES:", len(budgets))
    print("VERIFIED_FRAMES:", sum(n for _, n, _ in budgets))
    print("VERIFIED_UPDATES:", sum(k for _, _, k in budgets))
    print("NUMPY_VERSION:", np.__version__)
    print("GENERATOR_FOUNDATION=PASS")
