#!/usr/bin/env python3
"""Fine-tune a YOLO11 garment detector on the prepared Fashionpedia dataset.

Example:
    python training/train_yolo.py --model yolo11s.pt --epochs 80 --batch 8
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "fashionpedia_yolo" / "fashionpedia.yaml"
DEFAULT_PROJECT = PROJECT_ROOT / "training" / "runs"
WEIGHTS_DIR = PROJECT_ROOT / "training" / "weights"
KNOWN_MODEL_NAMES = {
    "yolo11n.pt",
    "yolo11s.pt",
    "yolo11m.pt",
    "yolo11l.pt",
    "yolo11x.pt",
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8m.pt",
    "yolov8l.pt",
    "yolov8x.pt",
}
MODEL_MIRRORS = (
    "https://hf-mirror.com/Ultralytics/YOLO11/resolve/main",
    "https://huggingface.co/Ultralytics/YOLO11/resolve/main",
)


def image_count(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(1 for path in directory.iterdir() if path.is_file())


def resolve_dataset_root(data_path: Path) -> Path:
    import yaml

    config = yaml.safe_load(data_path.read_text(encoding="utf-8")) or {}
    root = Path(config.get("path", data_path.parent))
    if not root.is_absolute():
        root = (data_path.parent / root).resolve()
    return root


def download_weight(url: str, destination: Path) -> None:
    temp = destination.with_suffix(destination.suffix + ".part")
    print(f"[model] downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as response, temp.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=1024 * 1024)
    if temp.stat().st_size < 100_000:
        temp.unlink(missing_ok=True)
        raise RuntimeError("downloaded model file is unexpectedly small")
    temp.replace(destination)
    print(f"[model] saved {destination} ({destination.stat().st_size / 1024 / 1024:.1f} MB)")


def resolve_model_source(model: str) -> str:
    model_path = Path(model).expanduser()
    if model_path.exists():
        return str(model_path.resolve())

    name = model_path.name
    for candidate in (WEIGHTS_DIR / name, PROJECT_ROOT / name, Path.cwd() / name):
        if candidate.exists():
            print(f"[model] using local weights: {candidate}")
            return str(candidate.resolve())

    if name not in KNOWN_MODEL_NAMES:
        return model

    destination = WEIGHTS_DIR / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    for base_url in MODEL_MIRRORS:
        try:
            download_weight(f"{base_url}/{name}", destination)
            return str(destination)
        except Exception as exc:
            print(f"[model] mirror failed ({base_url}): {exc}")
    raise SystemExit(
        f"Could not download {name} from the configured mirrors. "
        f"Download it manually into {destination} and pass --model {destination}."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Fashionpedia garment detector with Ultralytics YOLO.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="YOLO data YAML from prepare_fashionpedia.py build.")
    parser.add_argument("--model", default="yolo11s.pt", help="COCO-pretrained YOLO checkpoint (e.g. yolo11s.pt or yolo11m.pt).")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8, help="Lower to 4 if you hit GPU out-of-memory.")
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4, help="Set to 0 if Windows data-loader workers cause trouble.")
    parser.add_argument("--device", default="auto", help="auto / cpu / 0 / 1 ...")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of training images; use 0.05 for a quick smoke test.")
    parser.add_argument("--cache", action="store_true", help="Cache decoded images (needs enough RAM).")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name", default=None, help="Run name under --project.")
    return parser.parse_args(argv)


def resolve_device(value: str):
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is not installed. Install a CUDA build of torch and torchvision first.") from exc
    if value.lower() != "auto":
        return value
    if torch.cuda.is_available():
        return 0
    return "cpu"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_path = args.data.expanduser().resolve()
    if not data_path.exists():
        print(
            f"Data YAML not found: {data_path}\n"
            "Run: python training/prepare_fashionpedia.py build",
            file=sys.stderr,
        )
        return 2

    data_root = resolve_dataset_root(data_path)
    train_images = image_count(data_root / "images" / "train")
    val_images = image_count(data_root / "images" / "val")
    if train_images == 0:
        print(
            "The training split is empty. Download the official train files and rebuild:\n"
            "  python training/prepare_fashionpedia.py download --split train\n"
            "  python training/prepare_fashionpedia.py build",
            file=sys.stderr,
        )
        return 2
    if val_images == 0:
        print("The validation split is empty. Run prepare_fashionpedia.py build first.", file=sys.stderr)
        return 2

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        print(
            "Training dependencies are missing. Create the training environment first:\n"
            "  pip install -r training/requirements-train.txt\n"
            f"Original error: {exc}",
            file=sys.stderr,
        )
        return 2

    device = resolve_device(args.device)
    if str(device) == "cpu":
        print("[warn] CUDA is not available in this Python environment; training on CPU will be slow.")
    else:
        gpu_index = int(str(device)) if str(device).isdigit() else 0
        print(f"[gpu] {torch.cuda.get_device_name(gpu_index)}")

    run_name = args.name or f"fashionpedia_{Path(args.model).stem}"
    print(f"[data] {data_path}")
    print(f"[split] train={train_images} val={val_images}")
    print(f"[model] {args.model} | epochs={args.epochs} imgsz={args.imgsz} batch={args.batch} device={device}")

    model_source = resolve_model_source(args.model)
    model = YOLO(model_source)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=device,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        fraction=args.fraction,
        cache=args.cache,
        project=str(args.project.expanduser().resolve()),
        name=run_name,
        plots=True,
        verbose=True,
    )

    trainer = getattr(model, "trainer", None)
    save_dir = getattr(trainer, "save_dir", None) if trainer is not None else None
    if save_dir is not None:
        print(f"[saved] {save_dir}")
        print(f"[weights] {Path(save_dir) / 'weights' / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
