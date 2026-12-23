#!/usr/bin/env python3
"""Run the trained garment detector on images and optionally export detections as JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = PROJECT_ROOT / "training" / "runs" / "fashionpedia_yolo11s" / "weights" / "best.pt"
DEFAULT_PROJECT = PROJECT_ROOT / "training" / "runs"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict garments with a trained YOLO11 model.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--source", type=Path, required=True, help="Image file or directory.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT / "predict")
    parser.add_argument("--name", default="predict")
    parser.add_argument("--save-json", type=Path, default=None, help="Optional JSON file with all detections.")
    parser.add_argument("--nosave", action="store_true", help="Do not write annotated images.")
    return parser.parse_args(argv)


def resolve_device(value: str):
    import torch

    if value.lower() != "auto":
        return value
    return 0 if torch.cuda.is_available() else "cpu"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    weights = args.weights.expanduser().resolve()
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights}")
    if not args.source.exists():
        raise SystemExit(f"Source not found: {args.source}")

    from ultralytics import YOLO

    model = YOLO(str(weights))
    results = model.predict(
        source=str(args.source),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=resolve_device(args.device),
        save=not args.nosave,
        project=str(args.project.expanduser().resolve()),
        name=args.name,
        exist_ok=True,
        verbose=True,
    )
    results = list(results)
    records = []
    for result in results:
        names = result.names
        boxes = result.boxes
        image_path = str(result.path)
        if boxes is None or len(boxes) == 0:
            records.append({"image": image_path, "detections": []})
            continue
        detections = []
        for box, class_index, confidence in zip(boxes.xyxy.cpu().tolist(), boxes.cls.cpu().tolist(), boxes.conf.cpu().tolist()):
            class_index = int(class_index)
            detections.append(
                {
                    "class_id": class_index,
                    "label": names.get(class_index, str(class_index)),
                    "score": round(float(confidence), 5),
                    "box_xyxy": [round(float(value), 2) for value in box],
                }
            )
        records.append({"image": image_path, "detections": detections})

    if args.save_json:
        json_path = args.save_json.expanduser().resolve()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {json_path}")
    print(f"[predict] {len(records)} image(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
