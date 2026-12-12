"""
EXP-039 draft: transactional sequence publication.

No experiment execution is provided or authorized.
"""

from pathlib import Path
import json
import os
import shutil


def publish_verified_sequence(
    *,
    stage,
    final_directory,
    completion_record,
    required_artifacts,
):
    stage = Path(stage).resolve()
    final_directory = Path(final_directory).resolve()

    if (
        stage.parent.name != "_staging"
        or final_directory.parent != stage.parent.parent
        or not stage.is_dir()
        or final_directory.exists()
    ):
        raise ValueError("Invalid publication paths.")

    if type(completion_record) is not dict:
        raise TypeError("Invalid completion record.")

    if (
        completion_record.get("completion_status") != "COMPLETE"
        or completion_record.get("evaluation_eligible") is not True
        or completion_record.get("accounting_valid") is not True
    ):
        raise ValueError("Sequence completion not verified.")

    if (
        not isinstance(required_artifacts, (list, tuple))
        or not required_artifacts
    ):
        raise ValueError("Required artifacts must be specified.")

    for filename in required_artifacts:
        if (
            type(filename) is not str
            or not filename
            or Path(filename).name != filename
            or filename == "COMPLETED.json"
            or not (stage / filename).is_file()
        ):
            raise ValueError(
                f"Missing or invalid artifact: {filename}"
            )

    marker = stage / "COMPLETED.json"

    if marker.exists():
        raise FileExistsError(marker)

    # Validate JSON before creating the completion marker.
    serialized = json.dumps(
        completion_record,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    )

    try:
        with marker.open("x", encoding="utf-8") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())

        # Stage and final directory share the same output root.
        # The final directory appears only after marker creation.
        stage.rename(final_directory)

    except Exception:
        # Never leave a completion marker in an unpublished stage.
        if stage.is_dir() and marker.exists():
            marker.unlink()
        raise

    return final_directory / "COMPLETED.json"


def discard_unpublished_stage(stage):
    stage = Path(stage).resolve()

    if stage.parent.name != "_staging":
        raise ValueError("Refusing non-staging deletion.")

    if stage.exists():
        shutil.rmtree(stage)


def run_sequence_exp039(*args, **kwargs):
    raise NotImplementedError("Execution remains disabled.")


def run_full_exp039(*args, **kwargs):
    raise NotImplementedError("Execution remains disabled.")
