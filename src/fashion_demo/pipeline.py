"""Command-line pipeline that turns fashion photos into annotated results."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .analysis import analyze_person
from .models import ModelBundle, load_models, run_detection, run_segmentation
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
    score_threshold: float = 0.5,
    relevant_only: bool = True,
    max_objects: int = 20,
    split_ratio: float = 0.55,
    save_panel: bool = True,
    save_json: bool = True,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run the full detection + segmentation + visualization pipeline."""
    started = time.perf_counter()
    image = Image.open(image_path).convert("RGB")
    stem = image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    detections = run_detection(
        bundle,
        image,
        score_threshold=score_threshold,
        relevant_only=relevant_only,
        max_objects=max_objects,
    )
    t_detection = time.perf_counter() - t0

    t0 = time.perf_counter()
    segmentation = run_segmentation(bundle, image)
    t_segmentation = time.perf_counter() - t0
    mask = segmentation["mask"]
    has_mask = bool(mask.any())

    t0 = time.perf_counter()
    rgb = np.asarray(image)
    analysis = analyze_person(mask, rgb, split_ratio=split_ratio) if has_mask else {
        "mask_ratio": 0.0,
        "bbox_xyxy": None,
        "split_y": None,
        "split_ratio": split_ratio,
        "upper": {"pixel_count": 0, "dominant_colors": []},
        "lower": {"pixel_count": 0, "dominant_colors": []},
    }
    t_analysis = time.perf_counter() - t0

    t0 = time.perf_counter()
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
    )
    fusion_image = render_result(
        image,
        detections,
        mask=mask,
        split_ratio=split_ratio,
        show_boxes=True,
        show_mask=has_mask,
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
    record: dict[str, Any] = {
        "image": str(image_path),
        "image_name": image_path.name,
        "image_size": {"width": image.width, "height": image.height},
        "device": str(bundle.device),
        "models": {
            "detector": "torchvision Faster R-CNN ResNet-50 FPN",
            "detector_weights": str(bundle.detector_weights),
            "detector_metrics": bundle.detector_weights.meta.get("_metrics", {}),
            "segmenter": "torchvision DeepLabV3 ResNet-50",
            "segmenter_weights": str(bundle.segmenter_weights),
            "segmenter_metrics": bundle.segmenter_weights.meta.get("_metrics", {}),
        },
        "settings": {
            "score_threshold": score_threshold,
            "relevant_only": relevant_only,
            "max_objects": max_objects,
            "split_ratio": split_ratio,
        },
        "detections": detections,
        "detection_count": len(detections),
        "segmentation": {
            "class_name": segmentation["class_name"],
            "class_index": segmentation["class_index"],
            "mask_ratio": analysis["mask_ratio"],
            "mask_confidence": segmentation["confidence"],
            "mask_bbox_xyxy": analysis.get("bbox_xyxy"),
        },
        "analysis": analysis,
        "timings_seconds": {
            "detection": round(t_detection, 3),
            "segmentation": round(t_segmentation, 3),
            "analysis": round(t_analysis, 3),
            "visualization": round(t_visualization, 3),
            "total": round(elapsed, 3),
        },
        "outputs": {
            "result": str(result_path),
            "panel": str(panel_path) if save_panel else None,
        },
    }
    json_path = output_dir / f"{stem}.json"
    if save_json:
        json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        record["outputs"]["json"] = str(json_path)

    if not quiet:
        print(
            f"[done] {image_path.name}: {len(detections)} detection(s), "
            f"person mask {analysis['mask_ratio']:.1%}, {elapsed:.1f}s -> {result_path}"
        )
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fashion image detection + person-mask parsing demo (Faster R-CNN + DeepLabV3)."
    )
    parser.add_argument("--input", default="examples", help="Image file or directory (default: examples).")
    parser.add_argument("--output", default="results", help="Output directory (default: results).")
    parser.add_argument("--score-threshold", type=float, default=0.5, help="Detection score threshold.")
    parser.add_argument("--split-ratio", type=float, default=0.55, help="Waist split ratio within the person box.")
    parser.add_argument("--max-objects", type=int, default=20, help="Maximum number of detections to keep.")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda.")
    parser.add_argument("--all-classes", action="store_true", help="Show all COCO classes instead of fashion-related ones.")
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

    print(f"Loading pretrained models on device={args.device} ...")
    bundle = load_models(args.device)
    print(f"Device: {bundle.device}; images: {len(images)}")

    records: list[dict[str, Any]] = []
    for index, image_path in enumerate(images, start=1):
        if not args.quiet:
            print(f"[{index}/{len(images)}] {image_path.name}")
        records.append(
            process_image(
                image_path=image_path,
                output_dir=output_dir,
                bundle=bundle,
                score_threshold=args.score_threshold,
                relevant_only=not args.all_classes,
                max_objects=args.max_objects,
                split_ratio=args.split_ratio,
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
