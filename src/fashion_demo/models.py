"""Model loading and inference for Faster R-CNN and DeepLabV3."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    deeplabv3_resnet50,
)

# COCO classes that are useful for a fashion-oriented demo.  The pretrained
# Faster R-CNN is not a garment-category detector, so this list deliberately
# stays small and honest: a person plus the accessory classes that COCO has.
FASHION_CLASSES = ("person", "tie", "backpack", "handbag", "suitcase")

CLASS_ZH = {
    "person": "人物",
    "tie": "领带",
    "backpack": "背包",
    "handbag": "手提包",
    "suitcase": "行李箱",
}


@dataclass
class ModelBundle:
    """Loaded models and the metadata needed to read their predictions."""

    device: torch.device
    detector: torch.nn.Module
    detector_weights: Any
    segmenter: torch.nn.Module
    segmenter_weights: Any


def resolve_device(name: str = "auto") -> torch.device:
    """Resolve ``auto``/``cpu``/``cuda`` to an available torch device."""
    name = (name or "auto").lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def load_models(device_name: str = "auto") -> ModelBundle:
    """Download (first run) and load both pretrained torchvision models."""
    device = resolve_device(device_name)

    detector_weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    detector = fasterrcnn_resnet50_fpn(weights=detector_weights)
    detector = detector.to(device).eval()

    segmenter_weights = DeepLabV3_ResNet50_Weights.DEFAULT
    segmenter = deeplabv3_resnet50(weights=segmenter_weights)
    segmenter = segmenter.to(device).eval()

    return ModelBundle(
        device=device,
        detector=detector,
        detector_weights=detector_weights,
        segmenter=segmenter,
        segmenter_weights=segmenter_weights,
    )


def run_detection(
    bundle: ModelBundle,
    image: Image.Image,
    score_threshold: float = 0.5,
    relevant_only: bool = True,
    max_objects: int = 20,
) -> list[dict]:
    """Run Faster R-CNN and return boxes, labels and scores as plain dicts."""
    transform = bundle.detector_weights.transforms()
    tensor = transform(image).to(bundle.device)
    with torch.inference_mode():
        prediction = bundle.detector([tensor])[0]

    categories = list(bundle.detector_weights.meta["categories"])
    boxes = prediction["boxes"].detach().cpu().numpy()
    labels = prediction["labels"].detach().cpu().numpy()
    scores = prediction["scores"].detach().cpu().numpy()

    detections: list[dict] = []
    for box, label, score in zip(boxes, labels, scores):
        if float(score) < score_threshold:
            continue
        name = categories[int(label)]
        if relevant_only and name not in FASHION_CLASSES:
            continue
        detections.append(
            {
                "label": name,
                "label_zh": CLASS_ZH.get(name, name),
                "score": round(float(score), 4),
                "box_xyxy": [round(float(v), 2) for v in box],
            }
        )
        if len(detections) >= max_objects:
            break
    return detections


def run_segmentation(bundle: ModelBundle, image: Image.Image) -> dict:
    """Run DeepLabV3 and return the person mask and its confidence."""
    categories = list(bundle.segmenter_weights.meta["categories"])
    if "person" not in categories:
        raise RuntimeError("The pretrained DeepLabV3 weights have no person class.")
    person_index = categories.index("person")

    transform = bundle.segmenter_weights.transforms()
    tensor = transform(image).unsqueeze(0).to(bundle.device)
    with torch.inference_mode():
        logits = bundle.segmenter(tensor)["out"][0]
        probabilities = logits.softmax(dim=0)
        labels = probabilities.argmax(dim=0).detach().cpu().numpy()
        person_probability = probabilities[person_index].detach().cpu().numpy()

    mask_small = labels == person_index
    confidence = (
        float(person_probability[mask_small].mean()) if mask_small.any() else 0.0
    )

    mask_image = Image.fromarray((mask_small.astype(np.uint8) * 255), mode="L")
    mask_image = mask_image.resize(image.size, Image.Resampling.NEAREST)
    mask = np.asarray(mask_image) > 127

    return {
        "mask": mask,
        "confidence": round(confidence, 4),
        "class_name": "person",
        "class_index": person_index,
        "categories": categories,
    }
