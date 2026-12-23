"""High-level orchestration, caching and reproducibility helpers."""

from __future__ import annotations

import hashlib
import random
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image

from .analysis import analyze_person
from .garments import deduplicate_cross_model
from .models import (
    ModelBundle,
    RawInference,
    infer_raw,
    postprocess_detections,
    postprocess_segmentation,
)
from .pose import detect_pose_and_face


@dataclass
class AnalysisSettings:
    """All settings that control one end-to-end analysis request."""

    score_threshold: float = 0.4
    adaptive_score: bool = True
    adaptive_ratio: float = 0.7
    accessory_threshold: float = 0.5
    nms_iou: float = 0.35
    relevant_only: bool = True
    max_objects: int = 20
    input_short_side: int = 520
    input_max_side: int = 1333
    use_pose: bool = True
    use_skin_filter: bool = True
    use_morphology: bool = True
    split_ratio: float = 0.55
    head_trim: float = 0.10
    foot_trim: float = 0.05
    color_max_k: int = 4
    kmeans_n_init: int = 10
    random_state: int = 42
    use_amp: bool = True
    use_garment: bool = True
    garment_threshold: float = 0.25
    garment_iou: float = 0.5
    garment_max_det: int = 30
    dedup_cross_model: bool = True
    dedup_iou: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AnalysisResult:
    """Snapshots of the processed result, ready for rendering and JSON output."""

    image_width: int
    image_height: int
    device: str
    detections: list[dict[str, Any]]
    segmentation: dict[str, Any]
    analysis: dict[str, Any]
    pose: dict[str, Any]
    timings_seconds: dict[str, Any]
    model_info: dict[str, Any]
    settings: dict[str, Any]


class AnalysisCache:
    """Small LRU cache for raw model outputs and pose/face results."""

    def __init__(self, max_entries: int = 6):
        self.max_entries = max(1, int(max_entries))
        self._raw: OrderedDict[Any, RawInference] = OrderedDict()
        self._pose: OrderedDict[Any, dict[str, Any]] = OrderedDict()
        self._garment: OrderedDict[Any, list[dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()

    def _get_or_create(self, store: OrderedDict, key: Any, factory: Callable[[], Any]) -> tuple[Any, bool]:
        with self._lock:
            if key in store:
                store.move_to_end(key)
                return store[key], True
        value = factory()
        with self._lock:
            store[key] = value
            store.move_to_end(key)
            while len(store) > self.max_entries:
                store.popitem(last=False)
        return value, False

    def get_raw(self, key: Any, factory: Callable[[], RawInference]) -> tuple[RawInference, bool]:
        return self._get_or_create(self._raw, key, factory)

    def get_pose(self, key: Any, factory: Callable[[], dict[str, Any]]) -> tuple[dict[str, Any], bool]:
        return self._get_or_create(self._pose, key, factory)

    def get_garment(
        self, key: Any, factory: Callable[[], list[dict[str, Any]]]
    ) -> tuple[list[dict[str, Any]], bool]:
        return self._get_or_create(self._garment, key, factory)


def seed_everything(seed: int = 42) -> None:
    """Make Python, NumPy and PyTorch random sources reproducible."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _empty_pose(reason: str) -> dict[str, Any]:
    return {
        "pose_available": False,
        "face_available": False,
        "keypoints": {},
        "face_boxes": [],
        "face_scores": [],
        "backend": "mediapipe tasks (pose_landmarker_lite + blaze_face_short_range)",
        "error": reason,
    }


def _image_digest(image: Image.Image) -> str:
    return hashlib.sha1(image.tobytes()).hexdigest()


def analyze_image(
    bundle: ModelBundle,
    image: Image.Image,
    settings: AnalysisSettings | None = None,
    cache: AnalysisCache | None = None,
) -> AnalysisResult:
    """Run both branches, mask cleaning, pose parsing and colour statistics."""
    settings = settings or AnalysisSettings()
    image = image.convert("RGB") if image.mode != "RGB" else image
    seed_everything(settings.random_state)
    started = time.perf_counter()
    digest = _image_digest(image) if cache is not None else None

    def raw_factory() -> RawInference:
        return infer_raw(
            bundle,
            image,
            target_short_side=settings.input_short_side,
            target_max_side=settings.input_max_side,
            use_amp=settings.use_amp,
        )

    raw_t0 = time.perf_counter()
    if cache is not None:
        raw_key = (
            digest,
            settings.input_short_side,
            settings.input_max_side,
            bool(settings.use_amp),
            str(bundle.device),
        )
        raw, raw_cached = cache.get_raw(raw_key, raw_factory)
    else:
        raw, raw_cached = raw_factory(), False
    raw_wall = time.perf_counter() - raw_t0

    pose_seconds = 0.0
    pose_cached = False
    if settings.use_pose:
        pose_factory = lambda: detect_pose_and_face(np.asarray(image))
        pose_t0 = time.perf_counter()
        if cache is not None:
            pose, pose_cached = cache.get_pose((digest,), pose_factory)
        else:
            pose = pose_factory()
        pose_seconds = time.perf_counter() - pose_t0
    else:
        pose = _empty_pose("pose disabled by settings")

    garment_detections: list[dict[str, Any]] = []
    garment_seconds = 0.0
    garment_cached = False
    if settings.use_garment and bundle.garment_detector is not None:
        garment_t0 = time.perf_counter()
        garment_key = (
            digest,
            float(settings.garment_threshold),
            float(settings.garment_iou),
            int(settings.garment_max_det),
            str(bundle.device),
        )

        def garment_factory() -> list[dict[str, Any]]:
            return bundle.garment_detector.predict(
                image,
                conf_threshold=settings.garment_threshold,
                iou=settings.garment_iou,
                max_det=settings.garment_max_det,
            )

        if cache is not None:
            garment_detections, garment_cached = cache.get_garment(garment_key, garment_factory)
        else:
            garment_detections = garment_factory()
        garment_seconds = time.perf_counter() - garment_t0

    t0 = time.perf_counter()
    detections = postprocess_detections(
        raw,
        score_threshold=settings.score_threshold,
        adaptive_score=settings.adaptive_score,
        adaptive_ratio=settings.adaptive_ratio,
        accessory_threshold=settings.accessory_threshold,
        nms_iou=settings.nms_iou,
        relevant_only=settings.relevant_only,
        max_objects=settings.max_objects,
    )
    if garment_detections and settings.dedup_cross_model:
        detections = deduplicate_cross_model(
            detections,
            garment_detections,
            iou_threshold=settings.dedup_iou,
        )
    if garment_detections:
        detections = sorted(
            detections + garment_detections,
            key=lambda item: item["score"],
            reverse=True,
        )[: settings.max_objects]
    detection_postprocess = time.perf_counter() - t0

    t0 = time.perf_counter()
    segmentation = postprocess_segmentation(raw, use_morphology=settings.use_morphology)
    segmentation_postprocess = time.perf_counter() - t0

    t0 = time.perf_counter()
    analysis = analyze_person(
        segmentation["mask"],
        np.asarray(image),
        split_ratio=settings.split_ratio,
        pose=pose if settings.use_pose else None,
        use_pose=settings.use_pose,
        use_skin_filter=settings.use_skin_filter,
        color_max_k=settings.color_max_k,
        kmeans_n_init=settings.kmeans_n_init,
        random_state=settings.random_state,
        head_trim=settings.head_trim,
        foot_trim=settings.foot_trim,
    )
    analysis_seconds = time.perf_counter() - t0

    timings = {
        "preprocess": raw.timings.get("preprocess", 0.0) if not raw_cached else 0.0,
        "detection": raw.timings.get("detection", 0.0) if not raw_cached else 0.0,
        "segmentation": raw.timings.get("segmentation", 0.0) if not raw_cached else 0.0,
        "garment_detection": round(garment_seconds, 3),
        "garment_cached": bool(garment_cached),
        "pose": round(pose_seconds, 3),
        "detection_postprocess": round(detection_postprocess, 3),
        "segmentation_postprocess": round(segmentation_postprocess, 3),
        "analysis": round(analysis_seconds, 3),
        "raw_inference_wall": round(raw_wall, 3),
        "inference_cached": bool(raw_cached),
        "pose_cached": bool(pose_cached),
        "total": round(time.perf_counter() - started, 3),
    }

    model_info = {
        "detector": "torchvision Faster R-CNN ResNet-50 FPN",
        "detector_weights": str(bundle.detector_weights),
        "detector_metrics": bundle.detector_weights.meta.get("_metrics", {}),
        "segmenter": "torchvision DeepLabV3 ResNet-50",
        "segmenter_weights": str(bundle.segmenter_weights),
        "segmenter_metrics": bundle.segmenter_weights.meta.get("_metrics", {}),
        "garment_detector": (
            "Ultralytics YOLO11s (Fashionpedia main-27)"
            if bundle.garment_detector is not None
            else None
        ),
        "garment_weights": (
            str(bundle.garment_detector.weights_path)
            if bundle.garment_detector is not None
            else None
        ),
        "garment_classes": (
            len(bundle.garment_detector.names) if bundle.garment_detector is not None else 0
        ),
        "cross_model_dedup": (
            f"enabled (IoU >= {settings.dedup_iou:.2f}, YOLO preferred)"
            if settings.dedup_cross_model and bundle.garment_detector is not None
            else "disabled"
        ),
        "pose_face": pose.get("backend", "mediapipe tasks"),
    }

    return AnalysisResult(
        image_width=image.width,
        image_height=image.height,
        device=str(bundle.device),
        detections=detections,
        segmentation=segmentation,
        analysis=analysis,
        pose=pose,
        timings_seconds=timings,
        model_info=model_info,
        settings=settings.to_dict(),
    )


def build_record(
    result: AnalysisResult,
    image_name: str,
    image_path: str = "",
    outputs: dict[str, Any] | None = None,
    extra_timings: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build the JSON-serialisable record used by CLI, Web UI and inline demo."""
    segmentation = {
        "class_name": result.segmentation["class_name"],
        "class_index": result.segmentation["class_index"],
        "mask_ratio": result.analysis["mask_ratio"],
        "mask_confidence": result.segmentation["confidence"],
        "mask_bbox_xyxy": result.analysis.get("bbox_xyxy"),
        "processing": result.segmentation.get("processing", {}),
    }
    timings = dict(result.timings_seconds)
    if extra_timings:
        timings.update(extra_timings)
    record = {
        "image": image_path,
        "image_name": image_name,
        "image_size": {"width": result.image_width, "height": result.image_height},
        "device": result.device,
        "models": result.model_info,
        "settings": result.settings,
        "detections": result.detections,
        "detection_count": len(result.detections),
        "pose": {
            "pose_available": result.pose.get("pose_available", False),
            "face_available": result.pose.get("face_available", False),
            "backend": result.pose.get("backend"),
            "error": result.pose.get("error"),
            "keypoints": result.pose.get("keypoints", {}),
            "face_boxes": result.pose.get("face_boxes", []),
        },
        "segmentation": segmentation,
        "analysis": result.analysis,
        "timings_seconds": {key: (round(value, 3) if isinstance(value, float) else value) for key, value in timings.items()},
    }
    if outputs is not None:
        record["outputs"] = outputs
    return record
