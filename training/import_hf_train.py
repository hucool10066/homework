#!/usr/bin/env python3
"""Build the Fashionpedia training split from the Hugging Face parquet export.

The official S3 train archive is periodically very slow from some networks.  The
Hugging Face dataset contains the same official train split (45,623 images) as
seven parquet shards with embedded image bytes and COCO-style objects.  This
script reads those shards and writes YOLO-format train/val images + labels.

Before running this, build the held-out 1000-image test split and the official
validation leftovers with:
    python training/prepare_fashionpedia.py build
The script preserves the existing test split and the official val leftovers,
then adds a deterministic 5% of the HF train split to validation.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HF_DIR = PROJECT_ROOT / "datasets" / "fashionpedia" / "hf_train"
DEFAULT_YOLO_ROOT = PROJECT_ROOT / "datasets" / "fashionpedia_yolo"
DEFAULT_VAL_ANNOTATIONS = PROJECT_ROOT / "datasets" / "fashionpedia" / "annotations" / "instances_attributes_val2020.json"
DEFAULT_CATEGORIES = PROJECT_ROOT / "training" / "manifests" / "fashionpedia_main27_classes.json"


def image_extension(data: bytes) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".jpg"


def label_lines(
    category_ids: list[int],
    bboxes: list[list[float]],
    width: int,
    height: int,
    original_to_yolo: dict[int, int],
) -> list[str]:
    """Convert HF Fashionpedia objects to YOLO labels.

    Important: the Hugging Face parquet export stores bboxes as
    ``[x_min, y_min, x_max, y_max]``, while the official annotation JSONs use
    COCO-style ``[x, y, width, height]``.  Mixing these two formats produces
    labels that look consistent with HF validation but fail on the official
    validation/test labels.
    """
    lines: list[str] = []
    for category_id, bbox in zip(category_ids, bboxes):
        class_id = original_to_yolo.get(int(category_id))
        if class_id is None:
            continue
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [float(value) for value in bbox]
        if x2 <= x1 or y2 <= y1:
            continue
        x1 = max(0.0, x1)
        y1 = max(0.0, y1)
        x2 = min(float(width), x2)
        y2 = min(float(height), y2)
        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            continue
        lines.append(
            f"{class_id} {((x1 + x2) / 2 / width):.6f} {((y1 + y2) / 2 / height):.6f} "
            f"{((x2 - x1) / width):.6f} {((y2 - y1) / height):.6f}"
        )
    return lines


def is_validation_image(image_id: int, seed: int, fraction: float) -> bool:
    return random.Random(f"{seed}:{image_id}").random() < fraction


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import the Fashionpedia HF train parquet into YOLO train/val.")
    parser.add_argument("--hf-dir", type=Path, default=DEFAULT_HF_DIR)
    parser.add_argument("--yolo-root", type=Path, default=DEFAULT_YOLO_ROOT)
    parser.add_argument("--val-annotations", type=Path, default=DEFAULT_VAL_ANNOTATIONS)
    parser.add_argument("--classes-json", type=Path, default=DEFAULT_CATEGORIES)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=43)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    hf_dir = args.hf_dir.expanduser().resolve()
    yolo_root = args.yolo_root.expanduser().resolve()
    classes = json.loads(args.classes_json.read_text(encoding="utf-8"))
    original_to_yolo = {int(item["original_id"]): int(item["yolo_id"]) for item in classes}
    original_ids = set(original_to_yolo)
    print(f"[classes] {len(original_to_yolo)} classes")

    val_coco = json.loads(args.val_annotations.read_text(encoding="utf-8"))
    official_val_ids = {int(image["id"]) for image in val_coco["images"]}
    test_coco_path = yolo_root / "test1000_coco.json"
    test_ids = set()
    if test_coco_path.exists():
        test_ids = {int(image["id"]) for image in json.loads(test_coco_path.read_text(encoding="utf-8"))["images"]}

    parquet_files = sorted(hf_dir.glob("train-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No train-*.parquet files found in {hf_dir}")

    train_images = yolo_root / "images" / "train"
    train_labels = yolo_root / "labels" / "train"
    val_images = yolo_root / "images" / "val"
    val_labels = yolo_root / "labels" / "val"
    for directory in (train_images, train_labels, val_images, val_labels):
        directory.mkdir(parents=True, exist_ok=True)
    for directory in (train_images, train_labels):
        for path in directory.iterdir():
            if path.is_file():
                path.unlink()
    for directory in (val_images, val_labels):
        for path in directory.iterdir():
            if path.name.startswith("hf_"):
                path.unlink()
    # Ultralytics' cache hash is based on file names, not label contents.  Delete
    # old caches after rewriting labels or training can silently reuse stale boxes.
    for cache_file in (yolo_root / "labels").glob("*.cache"):
        cache_file.unlink()

    counts = {"train": 0, "val": 0}
    class_counts = collections.Counter()
    seen_ids: set[int] = set()
    skipped_duplicates = 0
    skipped_overlap = 0
    skipped_no_labels = 0
    total_rows = 0
    for file_index, parquet_path in enumerate(parquet_files, start=1):
        print(f"[read {file_index}/{len(parquet_files)}] {parquet_path.name}")
        parquet_file = pq.ParquetFile(parquet_path)
        for batch in parquet_file.iter_batches(
            batch_size=256,
            columns=["image_id", "image", "width", "height", "objects"],
        ):
            for row in batch.to_pylist():
                total_rows += 1
                image_id = int(row["image_id"])
                if image_id in seen_ids:
                    skipped_duplicates += 1
                    continue
                seen_ids.add(image_id)
                if image_id in official_val_ids or image_id in test_ids:
                    skipped_overlap += 1
                    continue
                objects = row.get("objects") or {}
                category_ids = [int(value) for value in (objects.get("category") or [])]
                bboxes = objects.get("bbox") or []
                lines = label_lines(
                    category_ids,
                    bboxes,
                    int(row["width"]),
                    int(row["height"]),
                    original_to_yolo,
                )
                if not lines:
                    skipped_no_labels += 1
                    continue
                split = "val" if is_validation_image(image_id, args.seed, args.val_fraction) else "train"
                image_bytes = row["image"]["bytes"]
                extension = image_extension(image_bytes)
                file_name = f"hf_{image_id:06d}{extension}"
                image_dir = val_images if split == "val" else train_images
                label_dir = val_labels if split == "val" else train_labels
                (image_dir / file_name).write_bytes(image_bytes)
                (label_dir / f"{Path(file_name).stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                counts[split] += 1
                class_counts.update(class_id for line in lines for class_id in [int(line.split()[0])])
                if (counts["train"] + counts["val"]) % 1000 == 0:
                    print(f"  written train={counts['train']} val={counts['val']}")

    stats_path = yolo_root / "dataset_stats.json"
    stats: dict[str, Any] = {}
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
    test_count = sum(1 for path in (yolo_root / "images" / "test").iterdir() if path.is_file())
    train_count = counts["train"]
    val_count = sum(1 for path in val_images.iterdir() if path.is_file())
    stats.update(
        {
            "train_ready": True,
            "train_source": "Hugging Face detection-datasets/fashionpedia train parquet (7 shards)",
            "split_image_counts": {"train": train_count, "val": val_count, "test": test_count},
            "hf_train_rows_read": total_rows,
            "hf_val_fraction": args.val_fraction,
            "hf_val_seed": args.seed,
            "hf_import_skipped": {
                "duplicate_image_ids": skipped_duplicates,
                "official_val_or_test_overlap": skipped_overlap,
                "no_main_class_labels": skipped_no_labels,
            },
        }
    )
    notes = stats.setdefault("notes", [])
    notes.append(
        "Training images/labels were imported from the Hugging Face Fashionpedia parquet export; "
        "validation = the remaining 158 official val images + 5% of HF train."
    )
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[summary] train={train_count} val={val_count} test={test_count} "
        f"skipped_duplicates={skipped_duplicates} skipped_overlap={skipped_overlap} "
        f"skipped_no_labels={skipped_no_labels}"
    )
    print(f"[stats] {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
