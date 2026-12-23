#!/usr/bin/env python3
"""Evaluate a trained garment detector on the held-out Fashionpedia 1000-image split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "fashionpedia_yolo" / "fashionpedia.yaml"
DEFAULT_WEIGHTS = PROJECT_ROOT / "training" / "runs" / "fashionpedia_yolo11s" / "weights" / "best.pt"
DEFAULT_PROJECT = PROJECT_ROOT / "training" / "runs"


def to_builtin(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a Fashionpedia garment detector.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--name", default=None)
    return parser.parse_args(argv)


def resolve_device(value: str):
    import torch

    if value.lower() != "auto":
        return value
    return 0 if torch.cuda.is_available() else "cpu"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    weights = args.weights.expanduser().resolve()
    data_path = args.data.expanduser().resolve()
    if not weights.exists():
        raise SystemExit(f"Weights not found: {weights}")
    if not data_path.exists():
        raise SystemExit(f"Data YAML not found: {data_path}")

    from ultralytics import YOLO

    run_name = args.name or f"eval_{args.split}"
    project = args.project.expanduser().resolve()
    device = resolve_device(args.device)
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_path),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(project),
        name=run_name,
        exist_ok=True,
        plots=True,
    )

    out_dir = project / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "weights": str(weights),
        "data": str(data_path),
        "split": args.split,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": str(device),
        "results_dict": to_builtin(getattr(metrics, "results_dict", {})),
        "speed_ms": to_builtin(getattr(metrics, "speed", {})),
    }
    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {summary_path}")
    print(json.dumps(summary["results_dict"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
