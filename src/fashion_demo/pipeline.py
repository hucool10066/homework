"""Command-line pipeline that turns fashion photos into annotated results."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from .analyzer import AnalysisSettings, analyze_image, build_record, seed_everything
from .models import ModelBundle, load_models
from .visualize import make_gallery, make_panel, render_result

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def collect_images(input_path: Path) -> list[Path]:
    """Accept a single image or a directory of images."""
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            path
            for path in input_path.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def process_image(
    image_path: Path,
    output_dir: Path,
    bundle: ModelBundle,
    settings: AnalysisSettings,
    save_panel: bool = True,
    save_json: bool = True,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run the full detection + segmentation + parsing pipeline on one image."""
    started = time.perf_counter()
    image = Image.open(image_path).convert("RGB")
    stem = image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    result = analyze_image(bundle, image, settings)
    mask = result.segmentation["mask"]
    has_mask = bool(mask.any())

    t0 = time.perf_counter()
    detection_image = render_result(
        image, result.detections, mask=None, show_boxes=True, show_mask=False
    )
    segmentation_image = render_result(
        image,
        detections=None,
        mask=mask,
        split_ratio=settings.split_ratio,
        show_boxes=False,
        show_mask=has_mask,
        analysis=result.analysis,
    )
    fusion_image = render_result(
        image,
        result.detections,
        mask=mask,
        split_ratio=settings.split_ratio,
        show_boxes=True,
        show_mask=has_mask,
        analysis=result.analysis,
    )
    result_path = output_dir / f"{stem}_result.jpg"
    fusion_image.save(result_path, quality=95, subsampling=0)

    panel_path = output_dir / f"{stem}_panel.jpg"
    if save_panel:
        panel = make_panel(
            image,
            detection_image,
            segmentation_image,
            fusion_image,
            caption=f"{image_path.name} · {image.width}×{image.height}",
        )
        panel.save(panel_path, quality=92, subsampling=0)
    t_visualization = time.perf_counter() - t0
    elapsed = time.perf_counter() - started

    outputs: dict[str, Any] = {
        "result": str(result_path),
        "panel": str(panel_path) if save_panel else None,
    }
    record = build_record(
        result,
        image_name=image_path.name,
        image_path=str(image_path),
        outputs=outputs,
        extra_timings={"visualization": round(t_visualization, 3), "total": round(elapsed, 3)},
    )
    json_path = output_dir / f"{stem}.json"
    if save_json:
        record["outputs"]["json"] = str(json_path)
        json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    if not quiet:
        print(
            f"[done] {image_path.name}: {len(result.detections)} detection(s), "
            f"mask {result.analysis['mask_ratio']:.1%}, {elapsed:.2f}s -> {result_path}"
        )
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fashion detection + person-mask parsing demo (Faster R-CNN + YOLO11s + DeepLabV3 + MediaPipe Pose)."
    )
    parser.add_argument("--input", default="examples", help="Image file or directory (default: examples).")
    parser.add_argument("--output", default="results", help="Output directory (default: results).")
    parser.add_argument("--score-threshold", type=float, default=0.4, help="Score floor for adaptive threshold (fixed threshold when adaptive scoring is disabled).")
    parser.add_argument("--adaptive-ratio", type=float, default=0.7, help="Per-class adaptive threshold = max(ratio * best score, floor).")
    parser.add_argument("--no-adaptive-score", dest="adaptive_score", action="store_false", help="Use a fixed score threshold instead of adaptive per-class thresholds.")
    parser.add_argument("--accessory-threshold", type=float, default=0.5, help="Score floor for accessory classes (tie/backpack/handbag/suitcase).")
    parser.add_argument("--nms-iou", type=float, default=0.35, help="Class-aware NMS IoU threshold.")
    parser.add_argument("--no-garment", dest="use_garment", action="store_false", help="Disable the Fashionpedia YOLO11s garment detector.")
    parser.add_argument("--garment-threshold", type=float, default=0.25, help="YOLO11s confidence threshold for garment/accessory classes.")
    parser.add_argument("--garment-iou", type=float, default=0.5, help="YOLO11s NMS IoU threshold.")
    parser.add_argument("--garment-model", default=None, help="Optional path to a YOLO11s garment checkpoint (overrides the default models/fashionpedia_yolo11s.pt).")
    parser.add_argument("--no-dedup", dest="dedup_cross_model", action="store_false", help="Disable cross-model accessory deduplication (YOLO priority).")
    parser.add_argument("--dedup-iou", type=float, default=0.5, help="IoU threshold for cross-model accessory deduplication.")
    parser.add_argument("--split-ratio", type=float, default=0.55, help="Fallback waist split ratio when reliable pose hips are unavailable.")
    parser.add_argument("--input-short-side", type=int, default=520, help="Shared short-side target size for detection and segmentation.")
    parser.add_argument("--input-max-side", type=int, default=1333, help="Maximum long-side of the shared target size.")
    parser.add_argument("--max-objects", type=int, default=20, help="Maximum number of detections to keep.")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda.")
    parser.add_argument("--all-classes", action="store_true", help="Show all COCO classes instead of fashion-related ones.")
    parser.add_argument("--no-pose", dest="use_pose", action="store_false", help="Disable MediaPipe pose waistline and fall back to geometric splitting.")
    parser.add_argument("--no-skin-filter", dest="use_skin_filter", action="store_false", help="Disable face/limb skin masking before colour clustering.")
    parser.add_argument("--no-morphology", dest="use_morphology", action="store_false", help="Disable mask closing/opening/largest-component cleanup.")
    parser.add_argument("--no-fp16", dest="use_amp", action="store_false", help="Disable CUDA FP16 autocast (CPU always runs FP32).")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed (default: 42).")
    parser.add_argument("--no-panel", action="store_true", help="Do not write 2x2 comparison panels.")
    parser.add_argument("--no-json", action="store_true", help="Do not write per-image JSON files.")
    parser.add_argument("--no-gallery", action="store_true", help="Do not write the batch gallery image.")
    parser.add_argument("--quiet", action="store_true", help="Reduce console output.")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    input_path = Path(args.input).expanduser()
    output_dir = Path(args.output).expanduser()
    images = collect_images(input_path)
    if not images:
        raise SystemExit(f"No images found in: {input_path}")

    seed_everything(args.seed)
    settings = AnalysisSettings(
        score_threshold=args.score_threshold,
        adaptive_score=args.adaptive_score,
        adaptive_ratio=args.adaptive_ratio,
        accessory_threshold=args.accessory_threshold,
        nms_iou=args.nms_iou,
        relevant_only=not args.all_classes,
        max_objects=args.max_objects,
        input_short_side=args.input_short_side,
        input_max_side=args.input_max_side,
        use_pose=args.use_pose,
        use_skin_filter=args.use_skin_filter,
        use_morphology=args.use_morphology,
        split_ratio=args.split_ratio,
        random_state=args.seed,
        use_amp=args.use_amp,
        use_garment=args.use_garment,
        garment_threshold=args.garment_threshold,
        garment_iou=args.garment_iou,
        dedup_cross_model=args.dedup_cross_model,
        dedup_iou=args.dedup_iou,
    )

    print(f"Loading pretrained models on device={args.device} ...")
    bundle = load_models(args.device, garment_model=args.garment_model, use_garment=args.use_garment)
    print(f"Device: {bundle.device}; images: {len(images)}")
    print(
        "Garment detector: "
        + (str(bundle.garment_detector.weights_path) if bundle.garment_detector is not None else "disabled")
    )

    records: list[dict[str, Any]] = []
    for index, image_path in enumerate(images, start=1):
        if not args.quiet:
            print(f"[{index}/{len(images)}] {image_path.name}")
        records.append(
            process_image(
                image_path=image_path,
                output_dir=output_dir,
                bundle=bundle,
                settings=settings,
                save_panel=not args.no_panel,
                save_json=not args.no_json,
                quiet=args.quiet,
            )
        )

    if len(records) > 1 and not args.no_gallery:
        gallery_items: list[tuple[Image.Image, str]] = []
        for record in records:
            result_path = Path(record["outputs"]["result"])
            gallery_items.append((Image.open(result_path).convert("RGB"), record["image_name"]))
        gallery = make_gallery(gallery_items)
        gallery_path = output_dir / "gallery.jpg"
        gallery.save(gallery_path, quality=92, subsampling=0)
        print(f"[gallery] {gallery_path}")

    total = sum(record["timings_seconds"]["total"] for record in records)
    print(f"Finished {len(records)} image(s) in {total:.1f}s. Outputs: {output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
