"""Mask geometry, pose-aware upper/lower regions and dominant colour analysis."""

from __future__ import annotations

import colorsys
from typing import Any

import numpy as np
from PIL import Image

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
    *,
    upper_top: int | None = None,
    split_y: int | None = None,
    lower_bottom: int | None = None,
) -> dict[str, Any]:
    """Split a person mask using either explicit boundaries or geometric defaults."""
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
    height = y1 - y0
    default_upper = y0 + head_trim * height
    default_split = y0 + split_ratio * height
    default_lower = y1 - foot_trim * height

    top = int(round(default_upper if upper_top is None else upper_top))
    split = int(round(default_split if split_y is None else split_y))
    bottom = int(round(default_lower if lower_bottom is None else lower_bottom))

    top = int(np.clip(top, y0, y1))
    split = int(np.clip(split, max(y0, top), y1))
    bottom = int(np.clip(bottom, min(y1, split), y1))

    rows = np.arange(mask.shape[0])[:, None]
    upper = mask & (rows >= top) & (rows < split)
    lower = mask & (rows >= split) & (rows < bottom)

    return {
        "bbox": bbox,
        "split_y": split,
        "upper": upper,
        "lower": lower,
        "upper_span": [top, split],
        "lower_span": [split, bottom],
    }


def _keypoint(
    pose: dict[str, Any] | None,
    name: str,
    min_confidence: float = 0.5,
) -> tuple[float, float, float] | None:
    if not pose:
        return None
    item = (pose.get("keypoints") or {}).get(name)
    if not item:
        return None
    visibility = float(item.get("visibility", 0.0))
    presence = float(item.get("presence", 0.0))
    if min(visibility, presence) < min_confidence:
        return None
    return float(item["x"]), float(item["y"]), min(visibility, presence)


def _pose_regions(
    mask: np.ndarray,
    pose: dict[str, Any] | None,
    *,
    head_trim: float = HEAD_TRIM,
    foot_trim: float = FOOT_TRIM,
    split_ratio: float = SPLIT_RATIO,
) -> dict[str, Any]:
    """Use hip keypoints as the waistline when shoulder/hip landmarks are reliable."""
    bbox = mask_bbox(mask)
    if bbox is None:
        return {
            "regions": region_masks(mask, head_trim=head_trim, foot_trim=foot_trim, split_ratio=split_ratio),
            "source": "empty",
            "pose_used": False,
            "shoulder_y": None,
            "hip_y": None,
            "effective_split_ratio": None,
            "pose_confidence": 0.0,
        }

    x0, y0, x1, y1 = bbox
    height = max(1, y1 - y0)
    defaults = region_masks(mask, head_trim=head_trim, foot_trim=foot_trim, split_ratio=split_ratio)
    default_result = {
        "regions": defaults,
        "source": "geometry",
        "pose_used": False,
        "shoulder_y": None,
        "hip_y": None,
        "effective_split_ratio": round((defaults["split_y"] - y0) / height, 4) if defaults["split_y"] else None,
        "pose_confidence": 0.0,
    }
    if not pose or not pose.get("pose_available"):
        return default_result

    shoulders = [item for item in (_keypoint(pose, "left_shoulder"), _keypoint(pose, "right_shoulder")) if item]
    hips = [item for item in (_keypoint(pose, "left_hip"), _keypoint(pose, "right_hip")) if item]
    if not shoulders or not hips:
        return default_result

    shoulder_y = min(item[1] for item in shoulders) - 0.02 * height
    hip_y = float(np.mean([item[1] for item in hips]))
    lower_bottom = y1 - foot_trim * height
    valid = (
        y0 + 0.03 * height <= shoulder_y <= y1 - 0.15 * height
        and y0 + 0.18 * height <= hip_y <= y1 - 0.01 * height
        and hip_y >= shoulder_y + 0.12 * height
        and lower_bottom > hip_y + 0.03 * height
    )
    if not valid:
        return default_result

    regions = region_masks(
        mask,
        head_trim=head_trim,
        foot_trim=foot_trim,
        split_ratio=split_ratio,
        upper_top=int(round(shoulder_y)),
        split_y=int(round(hip_y)),
        lower_bottom=int(round(lower_bottom)),
    )
    confidence = float(np.mean([item[2] for item in shoulders + hips]))
    return {
        "regions": regions,
        "source": "pose_keypoints",
        "pose_used": True,
        "shoulder_y": round(float(shoulder_y), 2),
        "hip_y": round(float(hip_y), 2),
        "effective_split_ratio": round(float((regions["split_y"] - y0) / height), 4),
        "pose_confidence": round(confidence, 4),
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


def _kmeans_plusplus(sample: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = sample.shape[0]
    centers = [sample[rng.integers(n)].copy()]
    closest = ((sample - centers[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        total = float(closest.sum())
        if total <= 0:
            index = int(rng.integers(n))
        else:
            index = int(rng.choice(n, p=closest / total))
        centers.append(sample[index].copy())
        closest = np.minimum(closest, ((sample - sample[index]) ** 2).sum(axis=1))
    return np.stack(centers).astype(np.float32)


def _kmeans_once(
    sample: np.ndarray,
    k: int,
    rng: np.random.Generator,
    n_init: int = 10,
    max_iter: int = 25,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run k-means with multiple restarts and return best centres/labels/inertia."""
    best: tuple[np.ndarray, np.ndarray, float] | None = None
    for _ in range(max(1, int(n_init))):
        centers = _kmeans_plusplus(sample, k, rng)
        labels = np.full(sample.shape[0], -1, dtype=np.int64)
        for _ in range(max_iter):
            distances = ((sample[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = distances.argmin(axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for cluster in range(k):
                members = sample[labels == cluster]
                if members.size:
                    centers[cluster] = members.mean(axis=0)
        inertia = float(((sample - centers[labels]) ** 2).sum())
        if best is None or inertia < best[2]:
            best = (centers.copy(), labels.copy(), inertia)
    if best is None:
        raise RuntimeError("k-means failed to find any initialization")
    return best


def _silhouette_score(
    sample: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    max_samples: int = 600,
) -> float:
    """Approximate silhouette score on a small deterministic subset."""
    n = sample.shape[0]
    if n > max_samples:
        indices = np.sort(rng.choice(n, max_samples, replace=False))
        sample = sample[indices]
        labels = labels[indices]
    unique_labels = np.unique(labels)
    if unique_labels.size < 2:
        return -1.0
    distances = np.sqrt(((sample[:, None, :] - sample[None, :, :]) ** 2).sum(axis=2))
    scores: list[float] = []
    for row in range(sample.shape[0]):
        own = labels == labels[row]
        own[row] = False
        if not own.any():
            continue
        a = float(distances[row, own].mean())
        b = min(float(distances[row, labels == other].mean()) for other in unique_labels if other != labels[row])
        denominator = max(a, b)
        scores.append((b - a) / denominator if denominator > 0 else 0.0)
    return float(np.mean(scores)) if scores else -1.0


def segment_colors(
    pixels: np.ndarray,
    max_k: int = 4,
    min_k: int = 2,
    n_init: int = 10,
    max_samples: int = 4000,
    random_state: int = 42,
) -> tuple[list[dict[str, Any]], int, float]:
    """Adaptive-K k-means with fixed seeding and >=10 restarts; returns colors, K, silhouette."""
    if pixels.size == 0:
        return [], 0, 0.0
    pixels = pixels.astype(np.float32)
    rng = np.random.default_rng(random_state)
    if pixels.shape[0] > max_samples:
        indices = rng.choice(pixels.shape[0], max_samples, replace=False)
        sample = pixels[indices]
    else:
        sample = pixels
    unique = np.unique(sample.astype(np.uint8), axis=0)
    if unique.shape[0] <= 1:
        center = sample.mean(axis=0)
        rgb = [int(round(float(v))) for v in center]
        return [
            {
                "name": color_name(tuple(float(v) for v in center)),
                "hex": rgb_to_hex(tuple(rgb)),
                "rgb": rgb,
                "ratio": 1.0,
            }
        ], 1, 0.0

    min_k = max(1, min(int(min_k), unique.shape[0]))
    max_k = max(min_k, min(int(max_k), unique.shape[0], sample.shape[0]))
    candidates = list(range(min_k, max_k + 1))
    if 1 not in candidates and max_k >= 1:
        candidates.insert(0, 1)
    best_choice: tuple[list[dict[str, Any]], int, float] | None = None
    for k in candidates:
        if k == 1:
            centers, labels, inertia = _kmeans_once(
                sample, 1, np.random.default_rng(random_state + 1), n_init=1
            )
            silhouette = -1.0
        else:
            centers, labels, inertia = _kmeans_once(
                sample, k, np.random.default_rng(random_state + k), n_init=n_init
            )
            # Use the same deterministic subset for every K so silhouette scores are comparable.
            silhouette = _silhouette_score(sample, labels, np.random.default_rng(random_state + 1))
        counts = np.bincount(labels, minlength=k).astype(np.float32)
        order = np.argsort(counts)[::-1]
        results = []
        for cluster in order:
            if counts[cluster] == 0:
                continue
            rgb = [int(round(float(v))) for v in centers[cluster]]
            results.append(
                {
                    "name": color_name(tuple(float(v) for v in centers[cluster])),
                    "hex": rgb_to_hex(tuple(rgb)),
                    "rgb": rgb,
                    "ratio": round(float(counts[cluster] / counts.sum()), 4),
                }
            )
        if best_choice is None or silhouette > best_choice[2]:
            best_choice = (results, k, silhouette)
    if best_choice is None:
        return [], 0, 0.0
    return best_choice


def dominant_colors(
    pixels: np.ndarray,
    max_k: int = 4,
    min_k: int = 2,
    n_init: int = 10,
    max_samples: int = 4000,
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper around adaptive-K clustering."""
    colors, _, _ = segment_colors(
        pixels, max_k=max_k, min_k=min_k, n_init=n_init,
        max_samples=max_samples, random_state=random_state,
    )
    return colors


def _capsule_mask(
    height: int,
    width: int,
    point_a: tuple[float, float],
    point_b: tuple[float, float],
    radius: float,
) -> np.ndarray:
    """Rasterise a thick line segment (a limb capsule) without OpenCV."""
    output = np.zeros((height, width), dtype=bool)
    x1, y1 = point_a
    x2, y2 = point_b
    xmin = max(0, int(np.floor(min(x1, x2) - radius)))
    xmax = min(width, int(np.ceil(max(x1, x2) + radius)) + 1)
    ymin = max(0, int(np.floor(min(y1, y2) - radius)))
    ymax = min(height, int(np.ceil(max(y1, y2) + radius)) + 1)
    if xmax <= xmin or ymax <= ymin:
        return output
    yy, xx = np.mgrid[ymin:ymax, xmin:xmax]
    dx, dy = x2 - x1, y2 - y1
    denominator = dx * dx + dy * dy
    if denominator < 1e-6:
        distance_sq = (xx - x1) ** 2 + (yy - y1) ** 2
    else:
        t = np.clip(((xx - x1) * dx + (yy - y1) * dy) / denominator, 0.0, 1.0)
        projection_x = x1 + t * dx
        projection_y = y1 + t * dy
        distance_sq = (xx - projection_x) ** 2 + (yy - projection_y) ** 2
    output[ymin:ymax, xmin:xmax] = distance_sq <= radius * radius
    return output


def _skin_color_components(rgb_image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r = rgb_image[..., 0].astype(np.float32)
    g = rgb_image[..., 1].astype(np.float32)
    b = rgb_image[..., 2].astype(np.float32)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    hsv = np.asarray(Image.fromarray(rgb_image).convert("HSV")).astype(np.float32)
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    generic = (
        (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127) & (y >= 45)
        & (hue <= 28) & (saturation >= 35) & (saturation <= 190) & (value >= 45)
    )
    return generic, y, cr, cb


def _skin_scope(
    pose: dict[str, Any] | None,
    bbox: list[int] | None,
    height: int,
    width: int,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Build an anatomically plausible skin-search scope from face boxes and limb keypoints."""
    if bbox is None:
        return None, {"enabled": False, "reason": "no mask bbox"}
    x0, y0, x1, y1 = bbox
    bbox_height = max(1, y1 - y0)
    keypoints = (pose or {}).get("keypoints") or {}
    face_boxes = (pose or {}).get("face_boxes") or []
    scope = np.zeros((height, width), dtype=bool)
    used_face_boxes = False
    used_limbs = False

    shoulder_points = [
        item for item in (_keypoint(pose, "left_shoulder"), _keypoint(pose, "right_shoulder")) if item
    ]
    shoulder_limit = (
        min(item[1] for item in shoulder_points) + 0.02 * bbox_height if shoulder_points else float(y1)
    )

    face_points = [
        item
        for item in (
            _keypoint(pose, "nose"),
            _keypoint(pose, "left_eye"),
            _keypoint(pose, "right_eye"),
            _keypoint(pose, "left_ear"),
            _keypoint(pose, "right_ear"),
            _keypoint(pose, "mouth_left"),
            _keypoint(pose, "mouth_right"),
        )
        if item
    ]
    if len(face_points) >= 2:
        xs = [item[0] for item in face_points]
        ys = [item[1] for item in face_points]
        pad_x = max(4.0, 0.15 * (max(xs) - min(xs)))
        pad_y = max(4.0, 0.15 * (max(ys) - min(ys)))
        fx0 = max(0, int(min(xs) - pad_x))
        fx1 = min(width, int(max(xs) + pad_x) + 1)
        fy0 = max(0, int(min(ys) - pad_y))
        fy1 = min(height, int(max(ys) + pad_y) + 1)
        scope[fy0:fy1, fx0:fx1] = True
        used_face_boxes = True
    for box in face_boxes:
        bx0, by0, bx1, by1 = [float(v) for v in box]
        # Face boxes can include hair/neck; only use the portion above the shoulder line.
        bx0 = max(0, int(np.floor(bx0)))
        by0 = max(0, int(np.floor(by0)))
        bx1 = min(width, int(np.ceil(bx1)))
        by1 = min(height, int(np.ceil(min(by1, shoulder_limit))))
        if bx1 > bx0 and by1 > by0:
            scope[by0:by1, bx0:bx1] = True
            used_face_boxes = True

    arm_radius = max(18.0, 0.035 * bbox_height)
    leg_radius = max(22.0, 0.05 * bbox_height)
    limb_segments = (
        ("left_shoulder", "left_elbow", arm_radius),
        ("left_elbow", "left_wrist", arm_radius),
        ("right_shoulder", "right_elbow", arm_radius),
        ("right_elbow", "right_wrist", arm_radius),
        ("left_hip", "left_knee", leg_radius),
        ("left_knee", "left_ankle", leg_radius),
        ("right_hip", "right_knee", leg_radius),
        ("right_knee", "right_ankle", leg_radius),
        ("left_ankle", "left_foot_index", arm_radius),
        ("right_ankle", "right_foot_index", arm_radius),
    )
    for start_name, end_name, radius in limb_segments:
        start = _keypoint(pose, start_name)
        end = _keypoint(pose, end_name)
        if not start or not end:
            continue
        scope |= _capsule_mask(height, width, start[:2], end[:2], radius)
        used_limbs = True

    if not used_face_boxes and not used_limbs:
        return None, {"enabled": False, "reason": "no reliable pose or face geometry"}
    return scope, {
        "enabled": True,
        "used_face_boxes": used_face_boxes,
        "used_limb_tubes": used_limbs,
        "arm_radius": round(arm_radius, 1),
        "leg_radius": round(leg_radius, 1),
    }


def build_skin_mask(
    rgb_image: np.ndarray,
    mask: np.ndarray,
    pose: dict[str, Any] | None,
    bbox: list[int] | None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Estimate skin pixels inside pose/face scope using HSV + YCrCb and face colour calibration."""
    height, width = mask.shape
    scope, meta = _skin_scope(pose, bbox, height, width)
    if scope is None:
        return None, meta
    generic, y, cr, cb = _skin_color_components(rgb_image)
    reference = generic & scope & mask
    if int(reference.sum()) < 50:
        meta.update({"enabled": False, "reason": "not enough skin-like face pixels"})
        return None, meta
    ref_y = float(np.median(y[reference]))
    ref_cr = float(np.median(cr[reference]))
    ref_cb = float(np.median(cb[reference]))
    skin = (
        generic
        & scope
        & mask
        & (np.abs(cr - ref_cr) <= 18)
        & (np.abs(cb - ref_cb) <= 18)
        & (y >= 0.45 * ref_y)
        & (y <= 1.35 * ref_y)
    )
    meta.update(
        {
            "reference_y": round(ref_y, 2),
            "reference_cr": round(ref_cr, 2),
            "reference_cb": round(ref_cb, 2),
            "skin_pixels": int(skin.sum()),
        }
    )
    return skin, meta


def analyze_person(
    mask: np.ndarray,
    rgb_image: np.ndarray,
    split_ratio: float = SPLIT_RATIO,
    pose: dict[str, Any] | None = None,
    use_pose: bool = True,
    use_skin_filter: bool = True,
    color_max_k: int = 4,
    kmeans_n_init: int = 10,
    random_state: int = 42,
    head_trim: float = HEAD_TRIM,
    foot_trim: float = FOOT_TRIM,
) -> dict[str, Any]:
    """Estimate regions and dominant colours, using pose waistline and skin filtering."""
    bbox = mask_bbox(mask)
    total = int(mask.size)
    if bbox is None:
        return {
            "mask_ratio": 0.0,
            "bbox_xyxy": None,
            "split_y": None,
            "split_ratio": split_ratio,
            "head_trim": head_trim,
            "foot_trim": foot_trim,
            "region_source": "empty",
            "pose_used": False,
            "shoulder_y": None,
            "hip_y": None,
            "effective_split_ratio": None,
            "pose_confidence": 0.0,
            "upper_span_y": None,
            "lower_span_y": None,
            "skin_filter": {"enabled": False, "reason": "empty mask"},
            "upper": {"pixel_count": 0, "garment_pixel_count": 0, "skin_removed_ratio": 0.0, "k": 0, "dominant_colors": []},
            "lower": {"pixel_count": 0, "garment_pixel_count": 0, "skin_removed_ratio": 0.0, "k": 0, "dominant_colors": []},
        }

    region_info = _pose_regions(
        mask, pose if use_pose else None,
        head_trim=head_trim, foot_trim=foot_trim, split_ratio=split_ratio,
    )
    regions = region_info["regions"]
    skin_mask = None
    skin_meta: dict[str, Any] = {"enabled": False, "reason": "disabled"}
    if use_skin_filter:
        skin_mask, skin_meta = build_skin_mask(rgb_image, mask, pose if use_pose else None, bbox)

    result: dict[str, Any] = {
        "mask_ratio": round(float(mask.sum() / total), 4) if total else 0.0,
        "bbox_xyxy": regions["bbox"],
        "split_y": regions["split_y"],
        "split_ratio": split_ratio,
        "head_trim": head_trim,
        "foot_trim": foot_trim,
        "region_source": region_info["source"],
        "pose_used": region_info["pose_used"],
        "shoulder_y": region_info["shoulder_y"],
        "hip_y": region_info["hip_y"],
        "effective_split_ratio": region_info["effective_split_ratio"],
        "pose_confidence": region_info["pose_confidence"],
        "upper_span_y": regions["upper_span"],
        "lower_span_y": regions["lower_span"],
        "skin_filter": skin_meta,
        "upper": {"pixel_count": 0, "garment_pixel_count": 0, "skin_removed_ratio": 0.0, "k": 0, "dominant_colors": []},
        "lower": {"pixel_count": 0, "garment_pixel_count": 0, "skin_removed_ratio": 0.0, "k": 0, "dominant_colors": []},
    }
    min_valid_pixels = 40
    for name in ("upper", "lower"):
        zone = regions[name]
        zone_count = int(zone.sum())
        valid_zone = zone & ~skin_mask if skin_mask is not None else zone
        valid_count = int(valid_zone.sum())
        fallback = False
        if valid_count < min_valid_pixels and zone_count >= min_valid_pixels:
            valid_zone = zone
            valid_count = zone_count
            fallback = True
        colors: list[dict[str, Any]] = []
        k_selected = 0
        silhouette = 0.0
        if valid_count > 0:
            colors, k_selected, silhouette = segment_colors(
                rgb_image[valid_zone],
                max_k=color_max_k,
                min_k=2,
                n_init=kmeans_n_init,
                max_samples=4000,
                random_state=random_state,
            )
        zone_result = result[name]
        zone_result.update(
            {
                "pixel_count": zone_count,
                "garment_pixel_count": valid_count,
                "skin_removed_ratio": round(1.0 - valid_count / zone_count, 4) if zone_count else 0.0,
                "k": int(k_selected),
                "silhouette": round(float(silhouette), 4),
                "dominant_colors": colors,
                "skin_fallback": fallback,
            }
        )
    return result
