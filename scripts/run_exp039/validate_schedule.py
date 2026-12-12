"""Read-only validation of frozen EXP-039 schedules."""

import hashlib
import json
from pathlib import Path


EXPECTED_SCHEDULE_HASHES = {
    42: "01644267169C50A8638F7033F5BEAB5D17CD9C0627B9309ACEC27CC40C5804A9",
    43: "07E37AD2DBD5DD5ABFCAD4168EA38971DF6E1F34B8FFFC665D2EEF75F63550D8",
    44: "58441E40C458087480AF8660E215E652FF496CC66070F6CB637B8D65D5A2F8BD",
}


def load_and_validate_schedule(path: Path, seed: int) -> dict:
    """Verify schedule identity, structure and frame selection."""

    if seed not in EXPECTED_SCHEDULE_HASHES:
        raise ValueError(f"Unsupported EXP-039 seed: {seed}")

    raw = Path(path).read_bytes()
    actual_hash = hashlib.sha256(raw).hexdigest().upper()

    if actual_hash != EXPECTED_SCHEDULE_HASHES[seed]:
        raise RuntimeError("Frozen schedule SHA-256 mismatch.")

    data = json.loads(raw)

    if type(data.get("seed")) is not int or data["seed"] != seed:
        raise RuntimeError("Schedule seed mismatch.")

    sequences = data.get("sequences")

    if not isinstance(sequences, list) or len(sequences) != 60:
        raise RuntimeError("Expected exactly 60 sequences.")

    names = []
    total_frames = 0
    total_updates = 0

    for entry in sequences:
        name = entry["sequence_name"]
        n = entry["frame_count"]
        k = entry["historical_update_budget"]
        selected = entry["selected_frame_indices"]
        strata = entry["strata"]

        if not isinstance(name, str) or not name:
            raise RuntimeError("Invalid sequence name.")

        if type(n) is not int or type(k) is not int:
            raise RuntimeError(f"{name}: invalid frame count or budget.")

        if not (0 <= k <= n):
            raise RuntimeError(f"{name}: invalid update budget.")

        if not isinstance(selected, list):
            raise RuntimeError(f"{name}: invalid frame selection.")

        if len(selected) != k:
            raise RuntimeError(f"{name}: selected-frame count mismatch.")

        if any(type(i) is not int for i in selected):
            raise RuntimeError(f"{name}: noninteger frame index.")

        if selected != sorted(set(selected)):
            raise RuntimeError(f"{name}: frame indices not sorted/unique.")

        if any(i < 0 or i >= n for i in selected):
            raise RuntimeError(f"{name}: frame index out of bounds.")

        if not isinstance(strata, list) or len(strata) != min(10, n):
            raise RuntimeError(f"{name}: invalid strata count.")

        previous_end = 0
        allocated_total = 0

        for stratum in strata:
            start = stratum["start_index"]
            end = stratum["end_index_exclusive"]
            count = stratum["frame_count"]
            allocated = stratum["allocated_updates"]

            if any(
                type(x) is not int
                for x in (start, end, count, allocated)
            ):
                raise RuntimeError(f"{name}: invalid stratum values.")

            if start != previous_end or end - start != count:
                raise RuntimeError(f"{name}: invalid stratum boundaries.")

            if not (0 <= allocated <= count):
                raise RuntimeError(f"{name}: invalid stratum allocation.")

            actual = sum(start <= i < end for i in selected)

            if actual != allocated:
                raise RuntimeError(f"{name}: stratum allocation mismatch.")

            previous_end = end
            allocated_total += allocated

        if previous_end != n or allocated_total != k:
            raise RuntimeError(f"{name}: incomplete strata coverage.")

        names.append(name)
        total_frames += n
        total_updates += k

    if names != sorted(set(names)):
        raise RuntimeError("Sequence names not sorted or unique.")

    if total_frames != 83791 or total_updates != 50683:
        raise RuntimeError("Unexpected EXP-039 population totals.")

    if (
        data.get("total_sequences") != 60
        or data.get("total_frames") != total_frames
        or data.get("total_scheduled_updates") != total_updates
    ):
        raise RuntimeError("Schedule header totals mismatch.")

    return data
