#!/usr/bin/env python3
"""Show detection + parsing results directly inside Python / Jupyter.

Typical use in a notebook:

    %matplotlib inline
    from demo_inline import show_demo
    show_demo("examples/03_green_coat.jpg")

Terminal use:

    python demo_inline.py --input examples/03_green_coat.jpg
    python demo_inline.py --input examples/03_green_coat.jpg --no-show
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fashion_demo.analyzer import AnalysisCache, AnalysisSettings, analyze_image
from src.fashion_demo.models import load_models
from src.fashion_demo.pipeline import collect_images
from src.fashion_demo.visualize import render_result

_BUNDLES = {}
_ANALYSIS_CACHE = AnalysisCache(max_entries=4)


def configure_chinese_font() -> None:
    """Make Matplotlib labels readable when Chinese fonts are installed."""
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for candidate in candidates:
        if not Path(candidate).exists():
            continue
        try:
            font_manager.fontManager.addfont(candidate)
            name = font_manager.FontProperties(fname=candidate).get_name()
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return
        except Exception:
            continue
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC"):
        if name in available:
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return


configure_chinese_font()


def get_bundle(device: str = "auto"):
    """Cache the loaded models so repeated calls in a notebook stay fast."""
    key = device.lower()
    if key not in _BUNDLES:
        _BUNDLES[key] = load_models(device)
    return _BUNDLES[key]


def _make_figure(original, detection_image, segmentation_image, fusion_image,
                 title: str, dpi: float = 130):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 11.5), dpi=dpi)
    panels = [
        (original, "原始图像"),
        (detection_image, "目标检测（Faster R-CNN + YOLO11s）"),
        (segmentation_image, "语义分割与区域估计（DeepLabV3 + Pose）"),
        (fusion_image, "融合结果（检测框 + 人体掩码 + 区域估计）"),
    ]
    for axis, (image, label) in zip(axes.flat, panels):
        axis.imshow(image)
        axis.set_title(label, fontsize=14, fontweight="bold", pad=8)
        axis.axis("off")
    fig.suptitle(title, fontsize=17, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.93, hspace=0.10, wspace=0.05)
    return fig


def show_demo(
    image_path,
    score_threshold: float = 0.4,
    split_ratio: float = 0.55,
    relevant_only: bool = True,
    device: str = "auto",
    show: bool = True,
    save_dir: str | Path | None = "inline_figures",
    dpi: float = 130,
    adaptive_ratio: float = 0.7,
    nms_iou: float = 0.35,
    accessory_threshold: float = 0.5,
    adaptive_score: bool = True,
    use_pose: bool = True,
    use_skin_filter: bool = True,
    use_garment: bool = True,
    garment_threshold: float = 0.25,
    dedup_cross_model: bool = True,
    dedup_iou: float = 0.5,
):
    """Run detection + segmentation and display a ready-to-read 2x2 figure.

    This function is intended to be called from a notebook or a normal Python
    process. With a Jupyter inline backend, ``plt.show()`` displays the figure
    directly in the output cell. It returns the figure and summary data.
    """
    path = Path(image_path)
    image = Image.open(path).convert("RGB")
    bundle = get_bundle(device)
    started = time.perf_counter()

    settings = AnalysisSettings(
        score_threshold=score_threshold,
        adaptive_score=adaptive_score,
        adaptive_ratio=adaptive_ratio,
        accessory_threshold=accessory_threshold,
        nms_iou=nms_iou,
        relevant_only=relevant_only,
        max_objects=20,
        use_pose=use_pose,
        use_skin_filter=use_skin_filter,
        split_ratio=split_ratio,
        use_garment=use_garment,
        garment_threshold=garment_threshold,
        dedup_cross_model=dedup_cross_model,
        dedup_iou=dedup_iou,
    )
    result = analyze_image(bundle, image, settings, cache=_ANALYSIS_CACHE)
    detections = result.detections
    mask = result.segmentation["mask"]
    analysis = result.analysis
    has_mask = bool(mask.any())

    detection_image = render_result(
        image, detections, mask=None, show_boxes=True, show_mask=False
    )
    segmentation_image = render_result(
        image,
        detections=None,
        mask=mask,
        split_ratio=split_ratio,
        show_boxes=False,
        show_mask=has_mask,
        analysis=analysis,
    )
    fusion_image = render_result(
        image,
        detections,
        mask=mask,
        split_ratio=split_ratio,
        show_boxes=True,
        show_mask=has_mask,
        analysis=analysis,
    )
    elapsed = time.perf_counter() - started
    mask_text = f"掩码占比 {analysis['mask_ratio'] * 100:.1f}%"
    region_text = "腰线：关键点" if analysis.get("pose_used") else "腰线：几何回退"
    title = (
        f"{path.name}  |  检测 {len(detections)} 个目标  |  {mask_text}  |  "
        f"{region_text}  |  {elapsed:.1f} s"
    )
    figure = _make_figure(image, detection_image, segmentation_image, fusion_image, title, dpi=dpi)

    saved_path = None
    if save_dir:
        output_dir = Path(save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_path = output_dir / f"{path.stem}_inline.png"
        figure.savefig(saved_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()

    summary = {
        "image": str(path),
        "detections": detections,
        "mask_ratio": analysis["mask_ratio"],
        "mask_confidence": result.segmentation["confidence"],
        "analysis": analysis,
        "pose_used": bool(analysis.get("pose_used")),
        "region_source": analysis.get("region_source"),
        "settings": settings.to_dict(),
        "elapsed_seconds": round(elapsed, 3),
        "saved_path": str(saved_path) if saved_path else None,
        "figure": figure,
    }
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Display detection and segmentation results inline with Matplotlib."
    )
    parser.add_argument("--input", default="examples/03_green_coat.jpg", help="Image file or folder.")
    parser.add_argument("--output", default="inline_figures", help="Where to save the rendered figures.")
    parser.add_argument("--score-threshold", type=float, default=0.4, help="Score floor for adaptive threshold.")
    parser.add_argument("--adaptive-ratio", type=float, default=0.7, help="Adaptive threshold = max(ratio * best class score, floor).")
    parser.add_argument("--no-adaptive-score", dest="adaptive_score", action="store_false", help="Use a fixed threshold instead of adaptive thresholds.")
    parser.add_argument("--accessory-threshold", type=float, default=0.5, help="Score floor for accessory classes.")
    parser.add_argument("--nms-iou", type=float, default=0.35, help="Class-aware NMS IoU threshold.")
    parser.add_argument("--split-ratio", type=float, default=0.55, help="Fallback upper/lower split ratio when pose hips are unavailable.")
    parser.add_argument("--no-pose", dest="use_pose", action="store_false", help="Disable MediaPipe pose waistline.")
    parser.add_argument("--no-skin-filter", dest="use_skin_filter", action="store_false", help="Disable face/limb skin masking before colour clustering.")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda.")
    parser.add_argument("--all-classes", action="store_true", help="Show all COCO classes.")
    parser.add_argument("--no-garment", dest="use_garment", action="store_false", help="Disable the Fashionpedia YOLO11s garment detector.")
    parser.add_argument("--garment-threshold", type=float, default=0.25, help="YOLO11s confidence threshold.")
    parser.add_argument("--no-dedup", dest="dedup_cross_model", action="store_false", help="Disable cross-model accessory deduplication.")
    parser.add_argument("--dedup-iou", type=float, default=0.5, help="Cross-model deduplication IoU threshold.")
    parser.add_argument("--dpi", type=float, default=130, help="Figure DPI.")
    parser.add_argument("--no-show", action="store_true", help="Only save, do not open a display window.")
    return parser


def main():
    args = build_parser().parse_args()
    images = collect_images(Path(args.input).expanduser())
    if not images:
        raise SystemExit(f"No images found in: {args.input}")
    bundle = get_bundle(args.device)
    print(f"Device: {bundle.device}; images: {len(images)}")
    for path in images:
        result = show_demo(
            path,
            score_threshold=args.score_threshold,
            split_ratio=args.split_ratio,
            relevant_only=not args.all_classes,
            device=args.device,
            show=not args.no_show,
            save_dir=args.output,
            dpi=args.dpi,
            adaptive_ratio=args.adaptive_ratio,
            nms_iou=args.nms_iou,
            accessory_threshold=args.accessory_threshold,
            adaptive_score=args.adaptive_score,
            use_pose=args.use_pose,
            use_skin_filter=args.use_skin_filter,
            use_garment=args.use_garment,
            garment_threshold=args.garment_threshold,
            dedup_cross_model=args.dedup_cross_model,
            dedup_iou=args.dedup_iou,
        )
        print(
            f"[done] {path.name}: {len(result['detections'])} detection(s), "
            f"mask {result['mask_ratio']:.1%}, {result['elapsed_seconds']:.2f}s -> {result['saved_path']}"
        )
        if args.no_show:
            plt.close(result["figure"])


if __name__ == "__main__":
    main()
