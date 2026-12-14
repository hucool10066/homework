"""Mask geometry, upper/lower region estimation and dominant colour analysis."""

from __future__ import annotations

import colorsys
from typing import Any

import numpy as np

# The upper/lower regions are estimated geometrically from the person mask,
# not predicted by a garment parser.  They are useful for a course demo and
# must be described as an approximation in the report.
HEAD_TRIM = 0.10
FOOT_TRIM = 0.05
SPLIT_RATIO = 0.55


def mask_bbox(mask: np.ndarray) -> list[int] | None:
    """Return [x0, y0, x1, y1) of the true pixels in a boolean mask."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def region_masks(
    mask: np.ndarray,
    head_trim: float = HEAD_TRIM,
    foot_trim: float = FOOT_TRIM,
    split_ratio: float = SPLIT_RATIO,
) -> dict[str, Any]:
    """Split a person mask into estimated garment zones."""
    bbox = mask_bbox(mask)
    if bbox is None:
        return {
            "bbox": None,
            "split_y": None,
            "upper": np.zeros_like(mask, dtype=bool),
            "lower": np.zeros_like(mask, dtype=bool),
            "upper_span": None,
            "lower_span": None,
        }

    x0, y0, x1, y1 = bbox
    bbox_height = y1 - y0
    split_y = int(round(y0 + split_ratio * bbox_height))
    upper_top = int(round(y0 + head_trim * bbox_height))
    lower_bottom = int(round(y1 - foot_trim * bbox_height))

    rows = np.arange(mask.shape[0])[:, None]
    upper = mask & (rows >= upper_top) & (rows < split_y)
    lower = mask & (rows >= split_y) & (rows < lower_bottom)

    return {
        "bbox": bbox,
        "split_y": split_y,
        "upper": upper,
        "lower": lower,
        "upper_span": [upper_top, split_y],
        "lower_span": [split_y, lower_bottom],
    }


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*[int(round(v)) for v in rgb])


def color_name(rgb: tuple[float, float, float]) -> str:
    """Map an RGB triple to a coarse Chinese colour name."""
    r, g, b = [v / 255.0 for v in rgb]
    hue, saturation, value = colorsys.rgb_to_hsv(r, g, b)
    hue *= 360.0

    if value < 0.16:
        return "黑色"
    if saturation < 0.18:
        if value > 0.88:
            return "白色"
        if value < 0.35:
            return "深灰色"
        return "灰色"

    if hue < 15 or hue >= 345:
        base = "红色"
    elif hue < 40:
        base = "橙色" if (saturation > 0.55 and value > 0.5) else "棕色"
    elif hue < 70:
        base = "黄色"
    elif hue < 165:
        base = "绿色"
    elif hue < 195:
        base = "青色"
    elif hue < 255:
        base = "蓝色"
    elif hue < 290:
        base = "紫色"
    elif saturation < 0.35:
        base = "粉色"
    else:
        base = "洋红色"

    if value < 0.34:
        return "深" + base
    return base


def dominant_colors(
    pixels: np.ndarray,
    k: int = 3,
    max_samples: int = 6000,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Run a tiny deterministic k-means over RGB pixels."""
    if pixels.size == 0:
        return []
    pixels = pixels.astype(np.float32)
    rng = np.random.default_rng(random_state)
    if pixels.shape[0] > max_samples:
        indices = rng.choice(pixels.shape[0], max_samples, replace=False)
        sample = pixels[indices]
    else:
        sample = pixels

    # Drop near-identical duplicates so k-means does not waste clusters.
    unique = np.unique(sample.astype(np.uint8), axis=0)
    k = max(1, min(k, unique.shape[0]))
    if k == 1:
        centers = unique.astype(np.float32)
    else:
        centers = unique[rng.choice(unique.shape[0], k, replace=False)].astype(np.float32)

    labels = np.zeros(sample.shape[0], dtype=np.int64)
    for _ in range(16):
        distances = ((sample[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = distances.argmin(axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for cluster in range(k):
            members = sample[labels == cluster]
            if members.size:
                centers[cluster] = members.mean(axis=0)

    counts = np.bincount(labels, minlength=k).astype(np.float32)
    order = np.argsort(counts)[::-1]
    results: list[dict[str, Any]] = []
    for cluster in order:
        if counts[cluster] == 0:
            continue
        rgb = centers[cluster]
        results.append(
            {
                "name": color_name(tuple(float(v) for v in rgb)),
                "hex": rgb_to_hex(tuple(int(round(v)) for v in rgb)),
                "rgb": [int(round(float(v))) for v in rgb],
                "ratio": round(float(counts[cluster] / counts.sum()), 4),
            }
        )
    return results


def analyze_person(
    mask: np.ndarray,
    rgb_image: np.ndarray,
    split_ratio: float = SPLIT_RATIO,
    top_k: int = 3,
) -> dict[str, Any]:
    """Estimate garment zones and their dominant colours from a person mask."""
    regions = region_masks(mask, split_ratio=split_ratio)
    total = int(mask.size)
    result: dict[str, Any] = {
        "mask_ratio": round(float(mask.sum() / total), 4) if total else 0.0,
        "bbox_xyxy": regions["bbox"],
        "split_y": regions["split_y"],
        "split_ratio": split_ratio,
        "head_trim": HEAD_TRIM,
        "foot_trim": FOOT_TRIM,
        "upper_span_y": regions["upper_span"],
        "lower_span_y": regions["lower_span"],
        "upper": {"pixel_count": int(regions["upper"].sum()), "dominant_colors": []},
        "lower": {"pixel_count": int(regions["lower"].sum()), "dominant_colors": []},
    }
    for name in ("upper", "lower"):
        zone = regions[name]
        zone_result = result[name]
        if zone.any():
            zone_result["dominant_colors"] = dominant_colors(rgb_image[zone], k=top_k)
    return result
