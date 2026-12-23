"""Overlay detection boxes and estimated garment zones on images."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .analysis import region_masks

# Palette
INK = (28, 36, 54)
PAPER = (247, 244, 239)
WHITE = (255, 255, 255)
CORAL = (242, 112, 89)
BLUE = (58, 123, 213)
GREEN = (46, 160, 130)
CYAN = (24, 151, 166)
YELLOW = (245, 190, 70)
VIOLET = (124, 92, 255)

BOX_COLORS = {
    "person": CORAL,
    "tie": CYAN,
    "handbag": YELLOW,
    "backpack": BLUE,
    "suitcase": (130, 100, 190),
}

FONT_CANDIDATES = (
    os.environ.get("FASHION_DEMO_FONT"),
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)


@lru_cache(maxsize=64)
def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Find a CJK-capable font; fall back to Pillow's default font."""
    candidates = list(FONT_CANDIDATES)
    if bold:
        bold_candidates = [
            "C:/Windows/Fonts/msyhbd.ttc",
            "C:/Windows/Fonts/simhei.ttf",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        ]
        candidates = bold_candidates + candidates
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _draw_chip(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
    text_fill: tuple[int, int, int] = WHITE,
    padding: int = 8,
) -> tuple[int, int, int, int]:
    """Draw a rounded label with a background and return its bounding box."""
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    width = right - left + padding * 2
    height = bottom - top + padding * 2
    x, y = xy
    draw.rounded_rectangle(
        (x, y, x + width, y + height), radius=6, fill=fill + (235,)
    )
    draw.text((x + padding - left, y + padding - top), text, font=font, fill=text_fill)
    return x, y, x + width, y + height


def draw_boxes(image: Image.Image, detections: Iterable[dict[str, Any]]) -> Image.Image:
    """Draw detection boxes and labels on a copy of the image."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas, "RGBA")
    short_side = min(canvas.size)
    line_width = max(2, short_side // 320)
    font = load_font(max(14, short_side // 45), bold=True)

    for detection in detections:
        x0, y0, x1, y1 = detection["box_xyxy"]
        label = detection["label"]
        role = detection.get("role")
        color = BOX_COLORS.get(label)
        if color is None:
            if role == "garment":
                color = VIOLET
            elif role == "accessory":
                color = CYAN
            else:
                color = CORAL
        draw.rectangle((x0, y0, x1, y1), outline=color + (255,), width=line_width)
        if role == "accessory":
            prefix = "配饰·"
        elif role == "garment":
            prefix = "服装·"
        else:
            prefix = ""
        text = f"{prefix}{detection.get('label_zh', label)} {detection['score']:.3f}"
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        chip_w = right - left + 16
        chip_h = bottom - top + 12
        chip_top = max(0, y0 - chip_h)
        draw.rectangle((x0, chip_top, x0 + chip_w, chip_top + chip_h), fill=color + (235,))
        draw.text((x0 + 8, chip_top + 4), text, font=font, fill=WHITE)
    return canvas


def _overlay_regions(
    canvas: Image.Image,
    mask: np.ndarray,
    regions: dict[str, Any],
    alpha: float = 0.42,
    draw_labels: bool = True,
) -> Image.Image:
    """Blend estimated upper/lower garment zones over the image."""
    rgb = np.asarray(canvas.convert("RGB")).astype(np.float32)
    overlay = rgb.copy()

    def blend(zone: np.ndarray, color: tuple[int, int, int]):
        if zone.any():
            color_array = np.array(color, dtype=np.float32)
            overlay[zone] = overlay[zone] * (1.0 - alpha) + color_array * alpha

    blend(regions["upper"], CORAL)
    blend(regions["lower"], BLUE)
    result = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB")

    if draw_labels:
        draw = ImageDraw.Draw(result, "RGBA")
        bbox = regions.get("bbox")
        font = load_font(max(13, min(result.size) // 55), bold=True)
        if bbox is not None:
            x0, y0, x1, y1 = bbox
            split_y = regions["split_y"]
            draw.line(
                (x0, split_y, x1, split_y), fill=(255, 255, 255, 190), width=2
            )
            label_x = min(max(x1 + 8, 4), max(4, result.width - 120))
            upper_start = regions.get("upper_span")[0] if regions.get("upper_span") else y0
            _draw_chip(draw, (label_x, max(0, upper_start + 4)), "上身估计", font, CORAL)
            _draw_chip(draw, (label_x, max(0, split_y + 6)), "下身估计", font, BLUE)
    return result


def _draw_legend(
    canvas: Image.Image,
    show_boxes: bool,
    show_mask: bool,
    detections: Iterable[dict[str, Any]] = (),
) -> Image.Image:
    """Add a compact legend to the bottom-left of an image."""
    draw = ImageDraw.Draw(canvas, "RGBA")
    font = load_font(max(13, min(canvas.size) // 55), bold=True)
    entries: list[tuple[str, tuple[int, int, int]]] = []
    detection_list = list(detections)
    if show_boxes:
        roles = {item.get("role", "other") for item in detection_list}
        if "primary" in roles or not roles:
            entries.append(("检测框：人物（Faster R-CNN）", CORAL))
        if "accessory" in roles:
            entries.append(("配饰框（单独标记）", CYAN))
        if "garment" in roles:
            entries.append(("服装检测（YOLO11s）", VIOLET))
        if "other" in roles:
            entries.append(("其他目标", YELLOW))
    if show_mask:
        entries.append(("语义分割：DeepLabV3", GREEN))
        entries.append(("上身估计区", CORAL))
        entries.append(("下身估计区", BLUE))
    if not entries:
        return canvas

    line_height = 30
    margin = 14
    box_width = 540
    box_height = line_height * len(entries) + margin * 2
    left = margin
    top = max(margin, canvas.height - box_height - margin)
    draw.rounded_rectangle(
        (left, top, left + box_width, top + box_height),
        radius=10,
        fill=(16, 22, 34, 185),
    )
    for index, (text, color) in enumerate(entries):
        y = top + margin + index * line_height
        draw.rounded_rectangle((left + 14, y + 5, left + 34, y + 20), radius=4, fill=color)
        draw.text((left + 44, y), text, font=font, fill=WHITE)
    return canvas


def render_result(
    image: Image.Image,
    detections: Iterable[dict[str, Any]] | None = None,
    mask: np.ndarray | None = None,
    split_ratio: float = 0.55,
    show_boxes: bool = True,
    show_mask: bool = True,
    show_legend: bool = True,
    show_region_labels: bool = True,
    analysis: dict[str, Any] | None = None,
) -> Image.Image:
    """Render detection boxes and/or the estimated segmentation overlay.

    When ``analysis`` is supplied, its pose-based (or fallback) upper/lower
    boundaries are reused so that colour statistics and the overlay agree.
    """
    detections = list(detections or [])
    if show_mask and mask is not None and mask.any():
        if analysis and analysis.get("split_y") is not None:
            regions = region_masks(
                mask,
                split_ratio=float(analysis.get("split_ratio", split_ratio)),
                upper_top=analysis["upper_span_y"][0] if analysis.get("upper_span_y") else None,
                split_y=analysis["split_y"],
                lower_bottom=analysis["lower_span_y"][1] if analysis.get("lower_span_y") else None,
            )
        else:
            regions = region_masks(mask, split_ratio=split_ratio)
        canvas = _overlay_regions(
            image.convert("RGB"),
            mask,
            regions,
            draw_labels=show_region_labels,
        )
    else:
        canvas = image.convert("RGB").copy()

    if show_boxes and detections:
        canvas = draw_boxes(canvas, detections)
    if show_legend:
        canvas = _draw_legend(canvas, show_boxes, show_mask and mask is not None and mask.any(), detections)
    return canvas


def _fit_image(image: Image.Image, max_width: int, max_height: int) -> Image.Image:
    ratio = min(max_width / image.width, max_height / image.height)
    size = (max(1, int(round(image.width * ratio))), max(1, int(round(image.height * ratio))))
    return image.resize(size, Image.Resampling.LANCZOS)


def make_panel(
    original: Image.Image,
    detection_image: Image.Image,
    segmentation_image: Image.Image,
    fusion_image: Image.Image,
    caption: str = "",
    cell_width: int = 560,
    cell_height: int = 760,
) -> Image.Image:
    """Build a 2x2 comparison panel for reports and slides."""
    cells = [
        (original, "原始图像", "INPUT"),
        (detection_image, "目标检测", "Faster R-CNN + YOLO11s"),
        (segmentation_image, "人体掩码与区域估计", "DeepLabV3 + Pose"),
        (fusion_image, "融合结果", "Detection + Parsing"),
    ]
    outer = 28
    gap = 20
    title_height = 74
    footer_height = 44
    panel_width = outer * 2 + cell_width * 2 + gap
    panel_height = outer * 2 + (title_height + cell_height) * 2 + gap + footer_height
    panel = Image.new("RGB", (panel_width, panel_height), PAPER)
    draw = ImageDraw.Draw(panel)

    title_font = load_font(30, bold=True)
    small_font = load_font(19)
    footer_font = load_font(20)

    for index, (image, title, subtitle) in enumerate(cells):
        row, col = divmod(index, 2)
        cell_x = outer + col * (cell_width + gap)
        cell_y = outer + row * (title_height + cell_height + gap)
        # Accent bar + titles
        draw.rounded_rectangle(
            (cell_x, cell_y + 6, cell_x + 6, cell_y + 40), radius=3, fill=CORAL
        )
        draw.text((cell_x + 18, cell_y), title, font=title_font, fill=INK)
        draw.text(
            (cell_x + 18, cell_y + 42), subtitle, font=small_font, fill=(120, 126, 138)
        )
        # Image card
        card_top = cell_y + title_height
        draw.rounded_rectangle(
            (cell_x - 2, card_top - 2, cell_x + cell_width + 2, card_top + cell_height + 2),
            radius=10,
            fill=(255, 255, 255),
            outline=(224, 218, 208),
            width=2,
        )
        fitted = _fit_image(image, cell_width - 12, cell_height - 12)
        paste_x = cell_x + (cell_width - fitted.width) // 2
        paste_y = card_top + (cell_height - fitted.height) // 2
        panel.paste(fitted, (paste_x, paste_y))

    footer_y = panel_height - footer_height - outer
    left_text = caption if caption else "时尚图像服装检测与解析演示系统"
    draw.text((outer, footer_y), left_text, font=footer_font, fill=(90, 96, 108))
    right_text = "COCO / PASCAL VOC / Fashionpedia · 课程演示"
    bbox = draw.textbbox((0, 0), right_text, font=footer_font)
    draw.text(
        (panel_width - outer - (bbox[2] - bbox[0]), footer_y),
        right_text,
        font=footer_font,
        fill=(90, 96, 108),
    )
    return panel


def make_gallery(
    images: list[tuple[Image.Image, str]],
    columns: int = 5,
    cell_width: int = 360,
    cell_height: int = 540,
    title: str = "时尚图像检测与解析结果",
) -> Image.Image:
    """Create a horizontal gallery image from the fused result images."""
    outer = 30
    gap = 18
    title_height = 80
    caption_height = 48
    rows = max(1, (len(images) + columns - 1) // columns)
    width = outer * 2 + columns * cell_width + (columns - 1) * gap
    height = (
        outer * 2
        + title_height
        + rows * cell_height
        + (rows - 1) * gap
        + caption_height
    )
    gallery = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(gallery)
    draw.text((outer, outer), title, font=load_font(34, bold=True), fill=INK)
    draw.text(
        (outer, outer + 48),
        "Faster R-CNN + YOLO11s 服装检测 + DeepLabV3 人体掩码 · 姿态腰线（不可用时几何回退）",
        font=load_font(18),
        fill=(120, 126, 138),
    )
    top = outer + title_height
    for index, (image, caption) in enumerate(images):
        row, col = divmod(index, columns)
        x = outer + col * (cell_width + gap)
        y = top + row * (cell_height + gap)
        draw.rounded_rectangle(
            (x - 2, y - 2, x + cell_width + 2, y + cell_height + 2),
            radius=10,
            fill=WHITE,
            outline=(224, 218, 208),
            width=2,
        )
        fitted = _fit_image(image, cell_width - 10, cell_height - 10)
        gallery.paste(
            fitted,
            (x + (cell_width - fitted.width) // 2, y + (cell_height - fitted.height) // 2),
        )
        draw.text(
            (x, y + cell_height + 10),
            caption,
            font=load_font(19, bold=True),
            fill=(70, 76, 90),
        )
    return gallery
