"""Frozen UA-DETRAC detector inference configuration and provenance."""

from __future__ import annotations

from dataclasses import dataclass

SOURCE_CHECKPOINT_SHA256 = (
    "D870EB51EFB7815FE73F4169924134CCE5AF12BD5714F605AF519C01DD28BA4A"
)
EXPECTED_ULTRALYTICS_VERSION = "8.4.131"

IMGSZ = 640
CONF = 0.001
NMS_IOU = 0.70
AGNOSTIC_NMS = False
MAX_DET = 1000


@dataclass(frozen=True)
class InferenceConfig:
    imgsz: int = IMGSZ
    conf: float = CONF
    nms_iou: float = NMS_IOU
    agnostic_nms: bool = AGNOSTIC_NMS
    max_det: int = MAX_DET


FROZEN_INFERENCE_CONFIG = InferenceConfig()

def verify_inference_provenance(checkpoint_path) -> dict[str, str]:
    """Verify frozen checkpoint identity and Ultralytics version before inference."""
    import hashlib
    from pathlib import Path

    import ultralytics

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint_sha256 = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest().upper()

    if checkpoint_sha256 != SOURCE_CHECKPOINT_SHA256:
        raise RuntimeError(
            "Checkpoint SHA256 mismatch: "
            f"expected {SOURCE_CHECKPOINT_SHA256}, got {checkpoint_sha256}"
        )

    if ultralytics.__version__ != EXPECTED_ULTRALYTICS_VERSION:
        raise RuntimeError(
            "Ultralytics version mismatch: "
            f"expected {EXPECTED_ULTRALYTICS_VERSION}, got {ultralytics.__version__}"
        )

    return {
        "checkpoint_sha256": checkpoint_sha256,
        "ultralytics_version": ultralytics.__version__,
    }

def predict_primary_frame(model, image_path) -> dict:
    """Run frozen detector inference on one frame and return primary car/bus predictions."""
    from pathlib import Path

    import numpy as np

    from .taxonomy import map_source_predictions_to_primary

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    verify_source_model_taxonomy(model)

    config = FROZEN_INFERENCE_CONFIG

    result = model.predict(
        source=str(image_path),
        imgsz=config.imgsz,
        conf=config.conf,
        iou=config.nms_iou,
        agnostic_nms=config.agnostic_nms,
        max_det=config.max_det,
        verbose=False,
    )[0]

    source_boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
    source_confidences = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
    source_classes = result.boxes.cls.detach().cpu().numpy().astype(np.float32)

    boxes, confidences, classes = map_source_predictions_to_primary(
        source_boxes,
        source_confidences,
        source_classes,
    )

    return {
        "boxes": boxes,
        "confidences": confidences,
        "classes": classes,
        "source_prediction_count": int(len(source_boxes)),
        "primary_prediction_count": int(len(boxes)),
    }

def verify_source_model_taxonomy(model) -> dict[int, str]:
    """Verify that the loaded detector exposes the frozen EXP-001 class taxonomy."""
    from .taxonomy import SOURCE_MODEL_CLASSES

    names = model.names

    if not isinstance(names, dict):
        raise RuntimeError(
            f"Unexpected model.names type: {type(names).__name__}; expected dict."
        )

    normalized_names = {int(k): str(v) for k, v in names.items()}

    if normalized_names != SOURCE_MODEL_CLASSES:
        raise RuntimeError(
            "Source-model taxonomy mismatch: "
            f"expected {SOURCE_MODEL_CLASSES}, got {normalized_names}"
        )

    return normalized_names
