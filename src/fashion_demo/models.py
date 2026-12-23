"""Model loading and shared inference for Faster R-CNN, DeepLabV3 and optional YOLO garments."""

from __future__ import annotations

import contextlib
import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.image_list import ImageList
from torchvision.models.segmentation import (
    DeepLabV3_ResNet50_Weights,
    deeplabv3_resnet50,
)
from torchvision.ops import nms
from torchvision.transforms.functional import pil_to_tensor

FASHION_CLASSES = ("person", "tie", "backpack", "handbag", "suitcase")
PRIMARY_CLASS = "person"
ACCESSORY_CLASSES = ("tie", "backpack", "handbag", "suitcase")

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
    garment_detector: Any | None = None


@dataclass
class SharedInput:
    """One resized RGB tensor shared by both branches."""

    original_size: tuple[int, int]  # (H, W)
    tensor: torch.Tensor  # [3, Ht, Wt] in [0, 1], on CPU
    target_size: tuple[int, int]  # (Ht, Wt)
    scale: float


@dataclass
class RawInference:
    """Raw outputs of the two pretrained models before business filtering."""

    boxes: np.ndarray  # [N, 4], original image coordinates
    labels: np.ndarray  # [N]
    scores: np.ndarray  # [N]
    categories: list[str]
    seg_person_mask: np.ndarray  # bool [Ht, Wt]
    seg_confidence: float
    seg_categories: list[str]
    original_size: tuple[int, int]
    target_size: tuple[int, int]
    timings: dict[str, float]


def resolve_device(name: str = "auto") -> torch.device:
    """Resolve ``auto``/``cpu``/``cuda`` to an available torch device."""
    name = (name or "auto").lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def load_models(
    device_name: str = "auto",
    garment_model: str | None = None,
    use_garment: bool = True,
) -> ModelBundle:
    """Download (first run) and load torchvision models plus the optional YOLO garment detector."""
    device = resolve_device(device_name)

    detector_weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    detector = fasterrcnn_resnet50_fpn(weights=detector_weights)
    detector = detector.to(device).eval()

    segmenter_weights = DeepLabV3_ResNet50_Weights.DEFAULT
    segmenter = deeplabv3_resnet50(weights=segmenter_weights)
    segmenter = segmenter.to(device).eval()

    garment_detector = None
    if use_garment:
        from .garments import load_garment_detector

        garment_detector = load_garment_detector(device, garment_model)

    return ModelBundle(
        device=device,
        detector=detector,
        detector_weights=detector_weights,
        segmenter=segmenter,
        segmenter_weights=segmenter_weights,
        garment_detector=garment_detector,
    )


def preprocess_image(
    image: Image.Image,
    target_short_side: int = 520,
    target_max_side: int = 1333,
) -> SharedInput:
    """Resize the RGB image once to the common input size used by both models.

    The detector and segmenter weights usually resize to different short sides.
    A shared canvas removes that mismatch and guarantees that both branches
    see exactly the same pixel layout. The mask is still resized back to the
    original width/height with nearest-neighbour interpolation later.
    """
    target_short_side = max(64, int(target_short_side))
    target_max_side = max(target_short_side, int(target_max_side))
    width, height = image.size
    min_dim = min(width, height)
    max_dim = max(width, height)
    if min_dim <= 0 or max_dim <= 0:
        raise ValueError("Invalid image size")
    scale = min(target_short_side / min_dim, target_max_side / max_dim)
    base = pil_to_tensor(image).float() / 255.0
    resized = F.interpolate(
        base.unsqueeze(0),
        scale_factor=scale,
        mode="bilinear",
        recompute_scale_factor=True,
        align_corners=False,
    )[0]
    return SharedInput(
        original_size=(height, width),
        tensor=resized,
        target_size=(int(resized.shape[-2]), int(resized.shape[-1])),
        scale=float(scale),
    )


def _infer_detection_raw(bundle: ModelBundle, prepared: SharedInput) -> dict[str, np.ndarray]:
    """Run the Faster R-CNN layers on the shared normalized tensor."""
    detector = bundle.detector
    transform = detector.transform
    device = bundle.device
    mean = torch.tensor(transform.image_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(transform.image_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    tensor = prepared.tensor.to(device).unsqueeze(0)
    normalized = (tensor - mean) / std
    batch = transform.batch_images([normalized[0]], size_divisible=transform.size_divisible)
    image_list = ImageList(batch, [prepared.target_size])

    features = detector.backbone(image_list.tensors)
    proposals, _ = detector.rpn(image_list, features, None)
    detections, _ = detector.roi_heads(features, proposals, image_list.image_sizes, None)
    detections = transform.postprocess(
        detections, image_list.image_sizes, [prepared.original_size]
    )
    prediction = detections[0]
    return {
        "boxes": prediction["boxes"].detach().cpu().numpy(),
        "labels": prediction["labels"].detach().cpu().numpy(),
        "scores": prediction["scores"].detach().cpu().numpy(),
    }


def _infer_segmentation_raw(bundle: ModelBundle, prepared: SharedInput) -> tuple[np.ndarray, float]:
    """Run DeepLabV3 on the same shared tensor and return the person mask."""
    segmenter = bundle.segmenter
    segmenter_transform = bundle.segmenter_weights.transforms()
    device = bundle.device
    mean = torch.tensor(segmenter_transform.mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(segmenter_transform.std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    tensor = prepared.tensor.to(device).unsqueeze(0)
    normalized = (tensor - mean) / std
    logits = segmenter(normalized)["out"][0]
    probabilities = logits.softmax(dim=0)
    categories = list(bundle.segmenter_weights.meta["categories"])
    person_index = categories.index("person")
    labels = probabilities.argmax(dim=0)
    person_probability = probabilities[person_index]
    mask_small = labels == person_index
    confidence = (
        float(person_probability[mask_small].mean().item()) if bool(mask_small.any()) else 0.0
    )
    return mask_small.detach().cpu().numpy(), confidence


def infer_raw(
    bundle: ModelBundle,
    image: Image.Image,
    target_short_side: int = 520,
    target_max_side: int = 1333,
    use_amp: bool = True,
) -> RawInference:
    """Preprocess once, run both models in one inference context, return raw outputs."""
    start = time.perf_counter()
    prepared = preprocess_image(image, target_short_side, target_max_side)
    t_preprocess = time.perf_counter() - start

    use_cuda_amp = bool(use_amp and bundle.device.type == "cuda")
    amp_context = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if use_cuda_amp
        else contextlib.nullcontext()
    )
    with torch.inference_mode(), amp_context:
        t0 = time.perf_counter()
        detection = _infer_detection_raw(bundle, prepared)
        t_detection = time.perf_counter() - t0
        t0 = time.perf_counter()
        person_mask, confidence = _infer_segmentation_raw(bundle, prepared)
        t_segmentation = time.perf_counter() - t0

    categories = list(bundle.detector_weights.meta["categories"])
    seg_categories = list(bundle.segmenter_weights.meta["categories"])
    return RawInference(
        boxes=detection["boxes"],
        labels=detection["labels"],
        scores=detection["scores"],
        categories=categories,
        seg_person_mask=person_mask.astype(bool),
        seg_confidence=round(confidence, 4),
        seg_categories=seg_categories,
        original_size=prepared.original_size,
        target_size=prepared.target_size,
        timings={
            "preprocess": round(t_preprocess, 3),
            "detection": round(t_detection, 3),
            "segmentation": round(t_segmentation, 3),
        },
    )


def _class_aware_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    iou_threshold: float,
) -> np.ndarray:
    """Apply NMS independently per class and return kept row indices."""
    if boxes.size == 0:
        return np.empty((0,), dtype=np.int64)
    keep_all: list[np.ndarray] = []
    boxes_t = torch.from_numpy(boxes).float()
    scores_t = torch.from_numpy(scores).float()
    for class_id in np.unique(labels):
        indices = np.flatnonzero(labels == class_id)
        if indices.size == 1:
            keep_all.append(indices)
            continue
        keep = nms(
            boxes_t[indices],
            scores_t[indices],
            float(iou_threshold),
        ).cpu().numpy()
        keep_all.append(indices[keep])
    if not keep_all:
        return np.empty((0,), dtype=np.int64)
    return np.concatenate(keep_all)


def postprocess_detections(
    raw: RawInference,
    score_threshold: float = 0.4,
    adaptive_score: bool = True,
    adaptive_ratio: float = 0.7,
    accessory_threshold: float = 0.5,
    nms_iou: float = 0.35,
    relevant_only: bool = True,
    max_objects: int = 20,
) -> list[dict]:
    """Filter raw detection outputs with adaptive per-class thresholds and NMS.

    ``score_threshold`` is the floor for the primary person class (and for
    all classes when adaptive scoring is disabled). Accessories keep their own
    floor so a high-scoring person cannot wipe out a legitimate handbag/tie.
    """
    if raw.boxes.size == 0:
        return []
    category_names = raw.categories
    selected_indices: list[np.ndarray] = []
    for class_id in np.unique(raw.labels):
        class_id_int = int(class_id)
        if class_id_int <= 0 or class_id_int >= len(category_names):
            continue
        name = category_names[class_id_int]
        if relevant_only and name not in FASHION_CLASSES:
            continue
        indices = np.flatnonzero(raw.labels == class_id)
        class_scores = raw.scores[indices]
        if class_scores.size == 0:
            continue
        if name == PRIMARY_CLASS or not relevant_only:
            floor = float(score_threshold)
        else:
            floor = float(accessory_threshold)
        threshold = max(floor, float(adaptive_ratio) * float(class_scores.max())) if adaptive_score else floor
        candidates = indices[class_scores >= threshold]
        if candidates.size == 0:
            continue
        if nms_iou and nms_iou > 0 and candidates.size > 1:
            kept = _class_aware_nms(
                raw.boxes[candidates], raw.scores[candidates], raw.labels[candidates], float(nms_iou)
            )
            candidates = candidates[kept]
        selected_indices.append(candidates)

    if not selected_indices:
        return []
    all_indices = np.concatenate(selected_indices)
    order = all_indices[np.argsort(raw.scores[all_indices])[::-1]]
    detections: list[dict] = []
    for row in order:
        class_id_int = int(raw.labels[row])
        name = category_names[class_id_int]
        if name == PRIMARY_CLASS:
            role = "primary"
        elif name in ACCESSORY_CLASSES:
            role = "accessory"
        else:
            role = "other"
        detections.append(
            {
                "label": name,
                "label_zh": CLASS_ZH.get(name, name),
                "score": round(float(raw.scores[row]), 4),
                "box_xyxy": [round(float(v), 2) for v in raw.boxes[row]],
                "role": role,
            }
        )
        if len(detections) >= max_objects:
            break
    return detections


def postprocess_segmentation(
    raw: RawInference,
    use_morphology: bool = True,
) -> dict[str, Any]:
    """Upscale labels with nearest-neighbour interpolation and clean the mask."""
    original_h, original_w = raw.original_size
    mask_image = Image.fromarray((raw.seg_person_mask.astype(np.uint8) * 255), mode="L")
    mask_image = mask_image.resize((original_w, original_h), Image.Resampling.NEAREST)
    mask = np.asarray(mask_image) > 127
    if mask.shape != (original_h, original_w):
        raise RuntimeError(
            f"Segmentation mask shape {mask.shape} does not match original image {(original_h, original_w)}"
        )

    processing: dict[str, Any] = {
        "nearest_neighbour_upscale": True,
        "morphology_applied": False,
        "raw_mask_ratio": round(float(mask.mean()), 4),
    }
    if use_morphology and bool(mask.any()):
        short_side = min(original_h, original_w)
        close_size = max(3, (short_side // 240) | 1)
        open_size = max(3, (short_side // 400) | 1)
        try:
            import cv2
        except Exception:
            cv2 = None
        if cv2 is not None:
            mask_u8 = mask.astype(np.uint8) * 255
            kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (close_size, close_size))
            kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (open_size, open_size))
            closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel_close)
            # Fill enclosed holes: flood the background from a 1-pixel zero frame.
            padded = cv2.copyMakeBorder(closed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            flood = padded.copy()
            flood_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
            cv2.floodFill(flood, flood_mask, (0, 0), 255)
            holes = cv2.bitwise_not(flood)
            filled_padded = cv2.bitwise_or(padded, holes)
            filled = filled_padded[1:-1, 1:-1]
            opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, kernel_open)
            component_count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
            if component_count > 1:
                largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                mask = labels == largest
            else:
                mask = opened > 0
            processing.update(
                {
                    "morphology_applied": True,
                    "backend": "opencv",
                    "close_kernel": close_size,
                    "open_kernel": open_size,
                    "components_before": int(max(0, component_count - 1)),
                    "components_after": 1 if bool(mask.any()) else 0,
                    "mask_ratio": round(float(mask.mean()), 4),
                }
            )
        else:
            try:
                from scipy import ndimage as ndi
                closed = ndi.binary_closing(
                    mask, structure=np.ones((close_size, close_size), dtype=bool)
                )
                filled = ndi.binary_fill_holes(closed)
                opened = ndi.binary_opening(
                    filled, structure=np.ones((open_size, open_size), dtype=bool)
                )
                labeled, component_count = ndi.label(opened)
                if component_count > 0:
                    counts = np.bincount(labeled.ravel())
                    counts[0] = 0
                    mask = labeled == int(counts.argmax())
                else:
                    mask = opened
                processing.update(
                    {
                        "morphology_applied": True,
                        "backend": "scipy",
                        "close_kernel": close_size,
                        "open_kernel": open_size,
                        "components_before": int(component_count),
                        "components_after": 1 if bool(mask.any()) else 0,
                        "mask_ratio": round(float(mask.mean()), 4),
                    }
                )
            except Exception as exc:  # pragma: no cover - dependency guard
                warnings.warn(f"mask morphology unavailable: {exc}")
    if not processing.get("morphology_applied"):
        processing["mask_ratio"] = processing["raw_mask_ratio"]

    return {
        "mask": mask,
        "confidence": raw.seg_confidence,
        "class_name": "person",
        "class_index": raw.seg_categories.index("person"),
        "categories": raw.seg_categories,
        "processing": processing,
    }


def run_detection(
    bundle: ModelBundle,
    image: Image.Image,
    score_threshold: float = 0.4,
    relevant_only: bool = True,
    max_objects: int = 20,
    adaptive_score: bool = True,
    adaptive_ratio: float = 0.7,
    accessory_threshold: float = 0.5,
    nms_iou: float = 0.35,
    target_short_side: int = 520,
    target_max_side: int = 1333,
    use_amp: bool = True,
) -> list[dict]:
    """Convenience wrapper around raw inference + adaptive NMS post-processing."""
    raw = infer_raw(
        bundle, image, target_short_side=target_short_side,
        target_max_side=target_max_side, use_amp=use_amp,
    )
    return postprocess_detections(
        raw, score_threshold=score_threshold, adaptive_score=adaptive_score,
        adaptive_ratio=adaptive_ratio, accessory_threshold=accessory_threshold,
        nms_iou=nms_iou, relevant_only=relevant_only, max_objects=max_objects,
    )


def run_segmentation(
    bundle: ModelBundle,
    image: Image.Image,
    target_short_side: int = 520,
    target_max_side: int = 1333,
    use_amp: bool = True,
    use_morphology: bool = True,
) -> dict:
    """Convenience wrapper around raw inference + mask post-processing."""
    raw = infer_raw(
        bundle, image, target_short_side=target_short_side,
        target_max_side=target_max_side, use_amp=use_amp,
    )
    return postprocess_segmentation(raw, use_morphology=use_morphology)
