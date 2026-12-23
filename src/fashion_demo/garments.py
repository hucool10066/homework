"""Optional Fashionpedia YOLO11s garment detector."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = PROJECT_ROOT / "models" / "fashionpedia_yolo11s.pt"
TRAINED_WEIGHTS_FALLBACK = (
    PROJECT_ROOT / "training" / "runs" / "fashionpedia_yolo11s" / "weights" / "best.pt"
)

GARMENT_CLASS_ZH = {
    "shirt_blouse": "衬衫/女衬衫",
    "top_t_shirt_sweatshirt": "上衣/T恤/卫衣",
    "sweater": "毛衣",
    "cardigan": "开衫",
    "jacket": "夹克",
    "vest": "背心",
    "pants": "长裤",
    "shorts": "短裤",
    "skirt": "半身裙",
    "coat": "大衣",
    "dress": "连衣裙",
    "jumpsuit": "连体衣",
    "cape": "披肩",
    "glasses": "眼镜",
    "hat": "帽子",
    "headband_head_covering_hair_accessory": "头饰",
    "tie": "领带",
    "glove": "手套",
    "watch": "手表",
    "belt": "腰带",
    "leg_warmer": "腿套",
    "tights_stockings": "连裤袜/长袜",
    "sock": "袜子",
    "shoe": "鞋",
    "bag_wallet": "包/钱包",
    "scarf": "围巾",
    "umbrella": "雨伞",
}

# These classes are styled and prefixed as accessories.  The rest are garments.
ACCESSORY_CLASSES = frozenset(
    {
        "glasses",
        "hat",
        "headband_head_covering_hair_accessory",
        "tie",
        "glove",
        "watch",
        "belt",
        "bag_wallet",
        "scarf",
        "umbrella",
    }
)


def _device_argument(device: Any) -> int | str:
    if isinstance(device, torch.device):
        if device.type == "cuda":
            return int(device.index or 0)
        return "cpu"
    text = str(device).lower()
    if text.startswith("cuda"):
        parts = text.split(":")
        if len(parts) == 2 and parts[1].isdigit():
            return int(parts[1])
        return 0
    return "cpu"


def resolve_garment_weights(weights_path: str | Path | None = None) -> Path | None:
    """Return the first existing fine-tuned detector path, if any."""
    candidates: list[Path] = []
    if weights_path:
        candidates.append(Path(weights_path).expanduser())
    env_path = os.environ.get("FASHION_GARMENT_MODEL")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.extend([DEFAULT_WEIGHTS, TRAINED_WEIGHTS_FALLBACK])
    for candidate in candidates:
        candidate = candidate.expanduser()
        if not candidate.is_absolute():
            candidate = (PROJECT_ROOT / candidate).resolve()
        if candidate.exists():
            return candidate
    return None


@dataclass
class GarmentDetector:
    """Small wrapper around an Ultralytics YOLO checkpoint.

    The model predicts the 27 Fashionpedia main categories.  Returned boxes are
    already converted to the same dictionary format used by the torchvision
    detector, so the rest of the demo can stay unchanged.
    """

    model: Any
    weights_path: Path
    device: Any
    names: dict[int, str]
    imgsz: int = 640

    def predict(
        self,
        image,
        conf_threshold: float = 0.25,
        iou: float = 0.5,
        max_det: int = 30,
    ) -> list[dict[str, Any]]:
        results = self.model.predict(
            source=image,
            imgsz=self.imgsz,
            conf=float(conf_threshold),
            iou=float(iou),
            max_det=int(max_det),
            device=_device_argument(self.device),
            save=False,
            verbose=False,
        )
        detections: list[dict[str, Any]] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.detach().cpu().numpy()
            scores = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy()
            for box, score, class_id in zip(xyxy, scores, classes):
                class_id = int(class_id)
                label = self.names.get(class_id, str(class_id))
                role = "accessory" if label in ACCESSORY_CLASSES else "garment"
                detections.append(
                    {
                        "label": label,
                        "label_zh": GARMENT_CLASS_ZH.get(label, label),
                        "score": round(float(score), 4),
                        "box_xyxy": [round(float(value), 2) for value in box],
                        "role": role,
                        "source": "fashionpedia_yolo11s",
                    }
                )
        return detections


def load_garment_detector(
    device: Any,
    weights_path: str | Path | None = None,
    imgsz: int = 640,
) -> GarmentDetector | None:
    """Load the fine-tuned YOLO detector; return None when not available."""
    resolved = resolve_garment_weights(weights_path)
    if resolved is None:
        warnings.warn(
            "Fashionpedia YOLO garment detector weights were not found; "
            "garment categories are disabled. Expected models/fashionpedia_yolo11s.pt."
        )
        return None
    try:
        from ultralytics import YOLO
    except ImportError:
        warnings.warn(
            "Ultralytics is not installed; garment categories are disabled. "
            "Install the training requirements to enable them."
        )
        return None
    except Exception as exc:  # pragma: no cover - import-time environment issue
        warnings.warn(f"Could not import Ultralytics; garment categories are disabled: {exc}")
        return None
    try:
        model = YOLO(str(resolved))
    except Exception as exc:  # pragma: no cover - invalid checkpoint
        warnings.warn(f"Could not load garment checkpoint {resolved}: {exc}")
        return None
    names = {int(key): value for key, value in dict(getattr(model, "names", {}) or {}).items()}
    return GarmentDetector(
        model=model,
        weights_path=resolved,
        device=device,
        names=names,
        imgsz=imgsz,
    )
