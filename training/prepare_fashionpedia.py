#!/usr/bin/env python3
"""Prepare a Fashionpedia garment-detection dataset in YOLO format.

The official Fashionpedia test split has no public annotations.  This script
therefore reserves exactly 1000 labelled images from the official validation
split as a held-out test set, and uses the remaining validation images (plus a
small split of the official training set) for validation.  Images are kept
outside Git (under datasets/).

Typical usage:
    python training/prepare_fashionpedia.py download --split val
    python training/prepare_fashionpedia.py build

    # For actual training:
    python training/prepare_fashionpedia.py download --split train
    python training/prepare_fashionpedia.py build
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_ROOT = PROJECT_ROOT / "datasets" / "fashionpedia"
DEFAULT_YOLO_ROOT = PROJECT_ROOT / "datasets" / "fashionpedia_yolo"

SOURCES = {
    "val_annotations": (
        "annotations/instances_attributes_val2020.json",
        "https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json",
    ),
    "val_images": (
        "archives/val_test2020.zip",
        "https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip",
    ),
    "train_annotations": (
        "annotations/instances_attributes_train2020.json",
        "https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_train2020.json",
    ),
    "train_images": (
        "archives/train2020.zip",
        "https://s3.amazonaws.com/ifashionist-dataset/images/train2020.zip",
    ),
}

# Fashionpedia's 27 main apparel categories have category IDs 0..26.
# IDs 27..45 are garment parts, closures and decorations.
MAIN_CATEGORY_IDS = frozenset(range(27))
USER_AGENT = "fashion-detector-training/1.0"


def format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def remote_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return int(response.headers.get("Content-Length", "0") or 0)


def download_file(url: str, destination: Path, force: bool = False) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    total = remote_size(url)
    if destination.exists() and not force:
        existing = destination.stat().st_size
        if total and existing == total:
            print(f"[skip] already downloaded: {destination} ({format_size(existing)})")
            return destination
        if total and existing > total:
            raise RuntimeError(
                f"Existing file is larger than expected: {destination} ({existing} > {total}). "
                "Use --force to replace it."
            )

    existing = 0 if force or not destination.exists() else destination.stat().st_size
    if existing and total and existing >= total:
        existing = 0
        destination.unlink(missing_ok=True)

    headers = {"User-Agent": USER_AGENT}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=headers)
    print(f"[download] {url}")
    print(f"           -> {destination} ({format_size(total) if total else 'unknown size'})")
    started = time.monotonic()
    last_report = started
    done = existing
    with urllib.request.urlopen(request, timeout=120) as response, destination.open(
        "ab" if existing and response.status == 206 else "wb"
    ) as handle:
        if existing and response.status != 206:
            done = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
            done += len(chunk)
            now = time.monotonic()
            if now - last_report >= 5:
                if total:
                    percent = done / total * 100
                    print(f"           {percent:5.1f}%  {format_size(done)} / {format_size(total)}")
                else:
                    print(f"           {format_size(done)}")
                last_report = now
    elapsed = time.monotonic() - started
    final_size = destination.stat().st_size
    if total and final_size != total:
        raise RuntimeError(f"Incomplete download: {destination} ({final_size} != {total})")
    print(f"[done] {destination} ({format_size(final_size)}, {elapsed:.1f}s)")
    return destination


def selected_source_names(split: str) -> list[str]:
    if split == "val":
        return ["val_annotations", "val_images"]
    if split == "train":
        return ["train_annotations", "train_images"]
    if split == "both":
        return ["val_annotations", "val_images", "train_annotations", "train_images"]
    raise ValueError(split)


def command_download(args: argparse.Namespace) -> int:
    raw_root = args.raw_root.expanduser().resolve()
    names = selected_source_names(args.split)
    for name in names:
        relative, url = SOURCES[name]
        download_file(url, raw_root / relative, force=args.force)
    print(f"Raw files ready under: {raw_root}")
    return 0


def sanitize_name(name: str) -> str:
    value = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_").lower()
    if not value:
        raise ValueError(f"Cannot sanitize class name: {name!r}")
    return value


def load_json(path: Path) -> dict[str, Any]:
    print(f"[load] {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def category_selection(categories: list[dict[str, Any]], mode: str) -> tuple[list[dict[str, Any]], dict[int, int]]:
    if mode == "main":
        selected = [category for category in categories if int(category["id"]) in MAIN_CATEGORY_IDS]
    elif mode == "all":
        selected = sorted(categories, key=lambda category: int(category["id"]))
    else:
        raise ValueError(f"Unknown class mode: {mode}")
    selected = sorted(selected, key=lambda category: int(category["id"]))
    original_to_yolo = {int(category["id"]): index for index, category in enumerate(selected)}
    return selected, original_to_yolo


def collect_records(coco: dict[str, Any], allowed_category_ids: set[int]) -> list[dict[str, Any]]:
    annotations_by_image: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for annotation in coco["annotations"]:
        category_id = int(annotation["category_id"])
        if category_id not in allowed_category_ids:
            continue
        bbox = annotation.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, width, height = [float(value) for value in bbox]
        if width <= 0 or height <= 0:
            continue
        annotations_by_image[int(annotation["image_id"])].append(
            {"category_id": category_id, "bbox": [x, y, width, height]}
        )

    records: list[dict[str, Any]] = []
    for image in sorted(coco["images"], key=lambda item: int(item["id"])):
        image_annotations = annotations_by_image.get(int(image["id"]))
        if not image_annotations:
            continue
        records.append(
            {
                "id": int(image["id"]),
                "file_name": image["file_name"],
                "width": int(image["width"]),
                "height": int(image["height"]),
                "annotations": image_annotations,
            }
        )
    return records


def make_label_lines(record: dict[str, Any], original_to_yolo: dict[int, int]) -> list[str]:
    width = float(record["width"])
    height = float(record["height"])
    lines: list[str] = []
    for annotation in record["annotations"]:
        class_id = original_to_yolo.get(int(annotation["category_id"]))
        if class_id is None:
            continue
        x, y, box_width, box_height = annotation["bbox"]
        x1 = max(0.0, x)
        y1 = max(0.0, y)
        x2 = min(width, x + box_width)
        y2 = min(height, y + box_height)
        if x2 - x1 < 1.0 or y2 - y1 < 1.0:
            continue
        center_x = ((x1 + x2) / 2.0) / width
        center_y = ((y1 + y2) / 2.0) / height
        normalized_width = (x2 - x1) / width
        normalized_height = (y2 - y1) / height
        lines.append(
            f"{class_id} {center_x:.6f} {center_y:.6f} "
            f"{normalized_width:.6f} {normalized_height:.6f}"
        )
    return lines


def find_members(archive: Path) -> dict[str, str]:
    print(f"[index] {archive}")
    with zipfile.ZipFile(archive) as zip_file:
        return {
            PurePosixPath(info.filename).name: info.filename
            for info in zip_file.infolist()
            if not info.is_dir()
        }


def write_split(
    split_name: str,
    records: list[dict[str, Any]],
    original_to_yolo: dict[int, int],
    source_archives: dict[str, Path],
    archive_members: dict[str, dict[str, str]],
    out_root: Path,
) -> dict[str, int]:
    image_dir = out_root / "images" / split_name
    label_dir = out_root / "labels" / split_name
    for directory in (image_dir, label_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)

    zip_handles = {
        source: zipfile.ZipFile(archive) for source, archive in source_archives.items()
    }
    missing: list[str] = []
    written = 0
    try:
        for index, record in enumerate(records, start=1):
            source = record["source"]
            file_name = record["file_name"]
            member = archive_members[source].get(file_name)
            if member is None:
                missing.append(file_name)
                continue
            label_lines = make_label_lines(record, original_to_yolo)
            if not label_lines:
                continue
            image_path = image_dir / file_name
            with zip_handles[source].open(member) as source_handle, image_path.open("wb") as target_handle:
                shutil.copyfileobj(source_handle, target_handle, length=1024 * 1024)
            label_path = label_dir / f"{Path(file_name).stem}.txt"
            label_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
            written += 1
            if index % 500 == 0:
                print(f"  [{split_name}] {index}/{len(records)}")
    finally:
        for zip_handle in zip_handles.values():
            zip_handle.close()

    if missing:
        preview = ", ".join(missing[:5])
        raise RuntimeError(
            f"{len(missing)} image(s) from the {split_name} split were not found in the archive: {preview}"
        )
    print(f"[write] {split_name}: {written} images")
    return {"images": written}


def yaml_quote(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def write_yolo_dataset_files(
    out_root: Path,
    class_categories: list[dict[str, Any]],
    stats: dict[str, Any],
    test_size: int,
    test_records: list[dict[str, Any]],
) -> None:
    names = [sanitize_name(category["name"]) for category in class_categories]
    if len(set(names)) != len(names):
        raise ValueError("Sanitized class names are not unique")

    lines = [
        f"path: {yaml_quote(out_root.resolve().as_posix())}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(names)}",
        "names:",
    ]
    lines.extend(f"  {index}: {yaml_quote(name)}" for index, name in enumerate(names))
    (out_root / "fashionpedia.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    classes = [
        {
            "yolo_id": index,
            "class_name": names[index],
            "original_id": int(category["id"]),
            "original_name": category["name"],
            "supercategory": category.get("supercategory"),
        }
        for index, category in enumerate(class_categories)
    ]
    (out_root / "classes.json").write_text(
        json.dumps(classes, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    stats = dict(stats)
    stats["class_names"] = names
    stats["num_classes"] = len(names)
    stats["dataset_yaml"] = str((out_root / "fashionpedia.yaml").resolve())
    (out_root / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_root / f"test{test_size}.txt").write_text(
        "\n".join(record["file_name"] for record in sorted(test_records, key=lambda r: r["id"])) + "\n",
        encoding="utf-8",
    )


def write_test_coco(
    path: Path,
    val_coco: dict[str, Any],
    test_records: list[dict[str, Any]],
    class_categories: list[dict[str, Any]],
    seed: int = 42,
) -> None:
    selected_ids = {record["id"] for record in test_records}
    category_ids = {int(category["id"]) for category in class_categories}
    images = [image for image in val_coco["images"] if int(image["id"]) in selected_ids]
    annotations = [
        annotation
        for annotation in val_coco["annotations"]
        if int(annotation["image_id"]) in selected_ids
        and int(annotation["category_id"]) in category_ids
    ]
    subset = {
        "info": val_coco.get("info", {}),
        "licenses": val_coco.get("licenses", []),
        "categories": class_categories,
        "images": sorted(images, key=lambda image: int(image["id"])),
        "annotations": sorted(annotations, key=lambda annotation: int(annotation["id"])),
        "selection": {
            "source": "Fashionpedia official validation split",
            "test_size": len(test_records),
            "seed": seed,
        },
    }
    path.write_text(json.dumps(subset, ensure_ascii=False), encoding="utf-8")
    print(f"[write] {path} ({len(images)} images, {len(annotations)} annotations)")


def command_build(args: argparse.Namespace) -> int:
    raw_root = args.raw_root.expanduser().resolve()
    out_root = args.out_root.expanduser().resolve()
    val_annotations = raw_root / SOURCES["val_annotations"][0]
    val_images = raw_root / SOURCES["val_images"][0]
    train_annotations = raw_root / SOURCES["train_annotations"][0]
    train_images = raw_root / SOURCES["train_images"][0]

    if not val_annotations.exists() or not val_images.exists():
        raise FileNotFoundError(
            "Fashionpedia validation files are missing. Run:\n"
            f"  python training/prepare_fashionpedia.py download --split val --raw-root {raw_root}"
        )

    val_coco = load_json(val_annotations)
    class_categories, original_to_yolo = category_selection(val_coco["categories"], args.class_mode)
    allowed_category_ids = set(original_to_yolo)
    print(
        f"[classes] mode={args.class_mode}: {len(class_categories)} classes from "
        f"Fashionpedia IDs {min(allowed_category_ids)}..{max(allowed_category_ids)}"
    )

    val_records = collect_records(val_coco, allowed_category_ids)
    if len(val_records) < args.test_size:
        raise ValueError(
            f"Only {len(val_records)} labelled validation images are available; "
            f"cannot reserve {args.test_size}."
        )

    test_rng = random.Random(args.seed)
    test_rng.shuffle(val_records)
    test_records = [{**record, "source": "val"} for record in val_records[: args.test_size]]
    val_extra_records = [{**record, "source": "val"} for record in val_records[args.test_size :]]

    train_ready = train_annotations.exists() and train_images.exists()
    train_records: list[dict[str, Any]] = []
    val_records_for_dataset = list(val_extra_records)
    if train_ready:
        train_coco = load_json(train_annotations)
        train_all_records = collect_records(train_coco, allowed_category_ids)
        train_rng = random.Random(args.seed + 1)
        train_rng.shuffle(train_all_records)
        val_from_train_count = int(round(len(train_all_records) * args.val_fraction))
        val_from_train_count = min(max(1, val_from_train_count), len(train_all_records) - 1)
        val_train_records = [
            {**record, "source": "train"} for record in train_all_records[:val_from_train_count]
        ]
        train_records = [
            {**record, "source": "train"} for record in train_all_records[val_from_train_count:]
        ]
        val_records_for_dataset.extend(val_train_records)
        print(
            f"[split] train={len(train_records)} val_train={len(val_train_records)} "
            f"val_extra={len(val_extra_records)}"
        )
    else:
        print(
            "[warn] Training files are not downloaded, so only test + preliminary validation "
            "splits will be built. Download train data and rerun build before training."
        )

    out_root.mkdir(parents=True, exist_ok=True)
    source_archives = {"val": val_images}
    archive_members = {"val": find_members(val_images)}
    if train_records:
        source_archives["train"] = train_images
        archive_members["train"] = find_members(train_images)

    split_records = {
        "train": train_records,
        "val": val_records_for_dataset,
        "test": test_records,
    }
    split_counts: dict[str, int] = {}
    for split_name, records in split_records.items():
        if not records:
            image_dir = out_root / "images" / split_name
            label_dir = out_root / "labels" / split_name
            for directory in (image_dir, label_dir):
                if directory.exists():
                    shutil.rmtree(directory)
                directory.mkdir(parents=True, exist_ok=True)
            split_counts[split_name] = 0
            continue
        split_counts[split_name] = write_split(
            split_name,
            records,
            original_to_yolo,
            source_archives,
            archive_members,
            out_root,
        )["images"]

    test_class_counts = collections.Counter()
    for record in test_records:
        for annotation in record["annotations"]:
            class_id = original_to_yolo.get(int(annotation["category_id"]))
            if class_id is not None:
                test_class_counts[class_id] += 1
    names = [sanitize_name(category["name"]) for category in class_categories]
    missing_test_classes = [names[index] for index in range(len(names)) if test_class_counts[index] == 0]
    if missing_test_classes:
        print("[warn] test split does not contain: " + ", ".join(missing_test_classes))

    stats = {
        "dataset": "Fashionpedia 2020",
        "source": {
            "repository": "https://github.com/cvdfoundation/fashionpedia",
            "download": "https://fashionpedia.github.io/home/Fashionpedia_download.html",
            "annotation_license": "CC BY 4.0 (images follow their original Flickr/Unsplash/etc. licenses)",
        },
        "class_mode": args.class_mode,
        "original_category_ids": [int(category["id"]) for category in class_categories],
        "seed": args.seed,
        "test_size": args.test_size,
        "val_fraction_from_train": args.val_fraction,
        "train_ready": bool(train_records),
        "split_image_counts": split_counts,
        "test_class_instance_counts": {
            names[index]: int(test_class_counts[index]) for index in range(len(names))
        },
        "test_missing_classes": missing_test_classes,
        "notes": [
            "The official Fashionpedia test split has no public annotations.",
            "The test split is the first 1000 images after shuffling the labelled official validation split with the fixed seed.",
            "When training data is present, validation is the remaining validation images plus a seeded fraction of the official train split.",
        ],
    }
    write_yolo_dataset_files(out_root, class_categories, stats, args.test_size, test_records)

    test_coco_path = out_root / f"test{args.test_size}_coco.json"
    write_test_coco(test_coco_path, val_coco, test_records, class_categories, seed=args.seed)

    print("[summary]")
    print(f"  output: {out_root}")
    print(f"  classes: {len(names)}")
    print(f"  images: {split_counts}")
    print(f"  test class instances: {dict(sorted(test_class_counts.items()))}")
    print(f"  test COCO labels: {test_coco_path}")
    print(f"  YOLO data yaml: {out_root / 'fashionpedia.yaml'}")
    if not train_records:
        print("  training split is empty until train archives are downloaded.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download Fashionpedia and build YOLO-format garment detection splits."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="Download official Fashionpedia files.")
    download.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    download.add_argument(
        "--split",
        choices=("val", "train", "both"),
        default="val",
        help="'val' contains the labelled images used for the 1000-image test split; "
        "'train' is needed for actual model training.",
    )
    download.add_argument("--force", action="store_true")
    download.set_defaults(func=command_download)

    build = subparsers.add_parser("build", help="Build YOLO images/labels and data YAML.")
    build.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    build.add_argument("--out-root", type=Path, default=DEFAULT_YOLO_ROOT)
    build.add_argument("--class-mode", choices=("main", "all"), default="main")
    build.add_argument("--test-size", type=int, default=1000)
    build.add_argument("--val-fraction", type=float, default=0.05)
    build.add_argument("--seed", type=int, default=42)
    build.set_defaults(func=command_build)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
