from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision  # Ensures Ultralytics NMS uses torchvision.ops.nms.

from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils import nms, ops

from src.ua_detrac.inference import (
    FROZEN_INFERENCE_CONFIG,
    verify_source_model_taxonomy,
)
from src.ua_detrac.taxonomy import (
    map_source_predictions_to_primary,
)


EXPECTED_BN_COUNT = 81
EXPECTED_CV3_PARAMETER_TENSORS = 42
CV3_PREFIX = "model.23.cv3."


def verify_unfused_structure(
    model,
) -> dict:
    """Verify the unfused EXP-001 model structure required by EXP-036/036C."""

    bn_count = sum(
        isinstance(
            module,
            nn.BatchNorm2d,
        )
        for module in model.modules()
    )

    cv3_parameter_names = tuple(
        name
        for name, _
        in model.named_parameters()
        if name.startswith(
            CV3_PREFIX
        )
    )

    if bn_count != EXPECTED_BN_COUNT:
        raise RuntimeError(
            "Unexpected unfused BatchNorm2d count: "
            f"expected {EXPECTED_BN_COUNT}, got {bn_count}."
        )

    if (
        len(
            cv3_parameter_names
        )
        != EXPECTED_CV3_PARAMETER_TENSORS
    ):
        raise RuntimeError(
            "Unexpected unfused cv3 parameter-tensor count: "
            f"expected {EXPECTED_CV3_PARAMETER_TENSORS}, "
            f"got {len(cv3_parameter_names)}."
        )

    return {
        "batchnorm2d_count":
            bn_count,

        "cv3_parameter_tensor_count":
            len(
                cv3_parameter_names
            ),

        "cv3_parameter_names":
            cv3_parameter_names,
    }


def load_unfused_source_model(
    checkpoint_path,
    device: str = "cuda:0",
):
    """Load EXP-001 without invoking YOLO.predict() or model fusion."""

    checkpoint_path = Path(
        checkpoint_path
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    wrapper = YOLO(
        str(
            checkpoint_path
        )
    )

    verify_source_model_taxonomy(
        wrapper
    )

    if wrapper.predictor is not None:
        raise RuntimeError(
            "Fresh YOLO wrapper unexpectedly already has a predictor."
        )

    model = (
        wrapper.model
        .to(device)
        .float()
        .eval()
    )

    verify_source_model_taxonomy(
        model
    )

    structure = (
        verify_unfused_structure(
            model
        )
    )

    if wrapper.predictor is not None:
        raise RuntimeError(
            "Unfused model loading unexpectedly created a predictor."
        )

    return (
        wrapper,
        model,
        structure,
    )


def preprocess_bgr_unfused(
    image_bgr: np.ndarray,
    model,
    device: str = "cuda:0",
) -> torch.Tensor:
    """Reproduce Ultralytics 8.4.131 single-image preprocessing without predictor creation."""

    if not isinstance(
        image_bgr,
        np.ndarray,
    ):
        raise TypeError(
            "image_bgr must be a numpy array."
        )

    if (
        image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
    ):
        raise ValueError(
            f"Expected HWC BGR image with 3 channels; got {image_bgr.shape}."
        )

    config = (
        FROZEN_INFERENCE_CONFIG
    )

    stride = int(
        model.stride.max().item()
    )

    letterbox = LetterBox(
        new_shape=(
            config.imgsz,
            config.imgsz,
        ),
        auto=True,
        stride=stride,
    )

    transformed = letterbox(
        image=image_bgr
    )

    transformed = (
        transformed[..., ::-1]
        .transpose(
            2,
            0,
            1,
        )
    )

    transformed = (
        np.ascontiguousarray(
            transformed
        )
    )

    tensor = torch.from_numpy(
        transformed
    )

    tensor = tensor.unsqueeze(
        0
    )

    tensor = tensor.to(
        device
    )

    tensor = tensor.float()

    tensor /= 255.0

    return tensor


def predict_primary_frame_unfused(
    model,
    image_path,
    device: str = "cuda:0",
) -> dict:
    """Run frozen detector semantics on an unfused DetectionModel."""

    image_path = Path(
        image_path
    )

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    verify_source_model_taxonomy(
        model
    )

    verify_unfused_structure(
        model
    )

    image_bgr = cv2.imread(
        str(
            image_path
        ),
        cv2.IMREAD_COLOR,
    )

    if image_bgr is None:
        raise RuntimeError(
            f"Failed to read image: {image_path}"
        )

    tensor = preprocess_bgr_unfused(
        image_bgr,
        model,
        device=device,
    )

    config = (
        FROZEN_INFERENCE_CONFIG
    )

    with torch.no_grad():

        raw = model(
            tensor
        )

        detections = (
            nms.non_max_suppression(
                raw,
                conf_thres=
                    config.conf,

                iou_thres=
                    config.nms_iou,

                classes=None,

                agnostic=
                    config.agnostic_nms,

                max_det=
                    config.max_det,

                nc=0,

                end2end=getattr(
                    model,
                    "end2end",
                    False,
                ),

                rotated=False,
            )[0]
            .clone()
        )

        detections[:, :4] = (
            ops.scale_boxes(
                tensor.shape[2:],
                detections[:, :4],
                image_bgr.shape,
            )
        )

    source_boxes = (
        detections[:, :4]
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.float32
        )
    )

    source_confidences = (
        detections[:, 4]
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.float32
        )
    )

    source_classes = (
        detections[:, 5]
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.float32
        )
    )

    (
        boxes,
        confidences,
        classes,
    ) = (
        map_source_predictions_to_primary(
            source_boxes,
            source_confidences,
            source_classes,
        )
    )

    return {
        "boxes":
            boxes,

        "confidences":
            confidences,

        "classes":
            classes,

        "source_prediction_count":
            int(
                len(
                    source_boxes
                )
            ),

        "primary_prediction_count":
            int(
                len(
                    boxes
                )
            ),

        "input_shape":
            tuple(
                int(x)
                for x
                in tensor.shape
            ),

        "original_shape":
            tuple(
                int(x)
                for x
                in image_bgr.shape[:2]
            ),
    }
