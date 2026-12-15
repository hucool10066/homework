#!/usr/bin/env python3
"""Gradio web demo for the fashion image detection and parsing project.

Run:
    python app.py
Then open http://127.0.0.1:7860 in a browser.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fashion_demo.analysis import analyze_person
from src.fashion_demo.models import load_models, run_detection, run_segmentation
from src.fashion_demo.visualize import make_panel, render_result

import gradio as gr

EXAMPLES_DIR = PROJECT_ROOT / "examples"
WEB_OUTPUTS = PROJECT_ROOT / "web_outputs"
EXAMPLE_IMAGES = [
    EXAMPLES_DIR / "01_urban_leather.jpg",
    EXAMPLES_DIR / "02_studio_leather.jpg",
    EXAMPLES_DIR / "03_green_coat.jpg",
    EXAMPLES_DIR / "04_flowing_gown.jpg",
    EXAMPLES_DIR / "05_outdoor_style.jpg",
]

_BUNDLE = None
_INFERENCE_LOCK = threading.Lock()


def ensure_models(device: str = "auto"):
    """Load both pretrained models once and reuse them for every request."""
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = load_models(device)
    return _BUNDLE


def prune_outputs(keep: int = 40) -> None:
    """Keep the output folder small; delete only old run directories we created."""
    if not WEB_OUTPUTS.exists():
        return
    runs = sorted(
        (path for path in WEB_OUTPUTS.iterdir() if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for old in runs[keep:]:
        try:
            if old.resolve().parent == WEB_OUTPUTS.resolve():
                shutil.rmtree(old, ignore_errors=True)
        except OSError:
            pass


def color_text(colors: list[dict], limit: int = 3) -> str:
    if not colors:
        return "—"
    items = []
    for color in colors[:limit]:
        items.append(f"{color['name']} {color['ratio'] * 100:.1f}%（`{color['hex']}`）")
    return "、".join(items)


def build_summary(record: dict, device: str) -> str:
    detections = record["detections"]
    if detections:
        shown = "、".join(
            f"{item['label_zh']} {item['score']:.3f}" for item in detections[:6]
        )
        if len(detections) > 6:
            shown += f" 等 {len(detections)} 个"
    else:
        shown = "未检测到时尚相关目标"

    seg = record["segmentation"]
    analysis = record["analysis"]
    has_mask = seg["mask_ratio"] > 0
    if has_mask:
        mask_line = (
            f"掩码占比 **{seg['mask_ratio'] * 100:.1f}%**，"
            f"掩码平均置信度 **{seg['mask_confidence']:.3f}**"
        )
        upper_colors = color_text(analysis["upper"]["dominant_colors"])
        lower_colors = color_text(analysis["lower"]["dominant_colors"])
        region_lines = [
            f"- **上身估计区主色**：{upper_colors}",
            f"- **下身估计区主色**：{lower_colors}",
        ]
    else:
        mask_line = "未分割到 person 掩码"
        region_lines = ["- 未生成区域颜色统计（掩码为空）"]

    elapsed = record["timings_seconds"]["total"]
    return "\n".join(
        [
            "### 本次解析摘要",
            f"- **检测结果**：{len(detections)} 个目标；{shown}",
            f"- **分割结果**：{mask_line}",
            *region_lines,
            f"- **处理耗时**：{elapsed:.2f} s（设备：{device.upper()}）",
        ]
    )


def run_demo(image, score_threshold: float, split_ratio: float, relevant_only: bool):
    """Handle one Gradio request: inference, analysis, saving and UI outputs."""
    if image is None:
        raise gr.Error("请先上传一张时尚图片，或点击下方示例图片。")
    try:
        if isinstance(image, (str, Path)):
            pil_image = Image.open(image)
        else:
            pil_image = image
        pil_image = pil_image.convert("RGB")
    except Exception as exc:
        raise gr.Error(f"图片读取失败：{exc}") from exc

    score_threshold = float(min(max(score_threshold, 0.1), 0.95))
    split_ratio = float(min(max(split_ratio, 0.30), 0.75))

    bundle = ensure_models()
    started = time.perf_counter()
    with _INFERENCE_LOCK:
        t0 = time.perf_counter()
        detections = run_detection(
            bundle,
            pil_image,
            score_threshold=score_threshold,
            relevant_only=bool(relevant_only),
            max_objects=20,
        )
        t_detection = time.perf_counter() - t0

        t0 = time.perf_counter()
        segmentation = run_segmentation(bundle, pil_image)
        t_segmentation = time.perf_counter() - t0
        mask = segmentation["mask"]
        has_mask = bool(mask.any())

        t0 = time.perf_counter()
        analysis = (
            analyze_person(mask, np.asarray(pil_image), split_ratio=split_ratio)
            if has_mask
            else {
                "mask_ratio": 0.0,
                "bbox_xyxy": None,
                "split_y": None,
                "split_ratio": split_ratio,
                "upper": {"pixel_count": 0, "dominant_colors": []},
                "lower": {"pixel_count": 0, "dominant_colors": []},
            }
        )
        t_analysis = time.perf_counter() - t0

        t0 = time.perf_counter()
        detection_image = render_result(
            pil_image, detections, mask=None, show_boxes=True, show_mask=False
        )
        segmentation_image = render_result(
            pil_image,
            detections=None,
            mask=mask,
            split_ratio=split_ratio,
            show_boxes=False,
            show_mask=has_mask,
        )
        fusion_image = render_result(
            pil_image,
            detections,
            mask=mask,
            split_ratio=split_ratio,
            show_boxes=True,
            show_mask=has_mask,
        )
        panel = make_panel(
            pil_image,
            detection_image,
            segmentation_image,
            fusion_image,
            caption=f"上传图片 · {pil_image.width}×{pil_image.height}",
        )
        t_visualization = time.perf_counter() - t0

    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
    output_dir = WEB_OUTPUTS / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    detection_path = output_dir / "detection.jpg"
    segmentation_path = output_dir / "segmentation.jpg"
    fusion_path = output_dir / "result.jpg"
    panel_path = output_dir / "panel.jpg"
    json_path = output_dir / "result.json"
    detection_image.save(detection_path, quality=95, subsampling=0)
    segmentation_image.save(segmentation_path, quality=95, subsampling=0)
    fusion_image.save(fusion_path, quality=95, subsampling=0)
    panel.save(panel_path, quality=92, subsampling=0)

    record = {
        "image_size": {"width": pil_image.width, "height": pil_image.height},
        "device": str(bundle.device),
        "models": {
            "detector": "torchvision Faster R-CNN ResNet-50 FPN",
            "detector_weights": str(bundle.detector_weights),
            "segmenter": "torchvision DeepLabV3 ResNet-50",
            "segmenter_weights": str(bundle.segmenter_weights),
        },
        "settings": {
            "score_threshold": score_threshold,
            "relevant_only": bool(relevant_only),
            "max_objects": 20,
            "split_ratio": split_ratio,
        },
        "detections": detections,
        "detection_count": len(detections),
        "segmentation": {
            "class_name": "person",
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
            "total": round(time.perf_counter() - started, 3),
        },
        "outputs": {
            "detection": str(detection_path),
            "segmentation": str(segmentation_path),
            "result": str(fusion_path),
            "panel": str(panel_path),
            "json": str(json_path),
        },
    }
    json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    prune_outputs()
    summary = build_summary(record, str(bundle.device))
    files = [str(fusion_path), str(panel_path), str(json_path)]
    return (
        summary,
        str(fusion_path),
        str(panel_path),
        str(detection_path),
        str(segmentation_path),
        record,
        files,
    )


CSS = """
.gradio-container {
  max-width: 1460px !important;
  margin: 0 auto !important;
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif !important;
}
.hero {
  background: linear-gradient(120deg, #1C2436 0%, #273350 100%);
  border-radius: 22px;
  padding: 26px 30px 24px 30px;
  color: #FFFFFF;
  margin: 6px 0 14px 0;
}
.hero .eyebrow {
  color: #F27059;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 1.6px;
}
.hero h1 {
  color: #FFFFFF;
  font-size: 30px;
  line-height: 1.25;
  margin: 8px 0 6px 0;
  font-weight: 700;
}
.hero p {
  color: #C9CDD8;
  font-size: 14px;
  margin: 0;
  line-height: 1.6;
}
.hero .chips {
  margin-top: 14px;
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.hero .chip {
  background: #2B354B;
  color: #FFFFFF;
  border-radius: 999px;
  padding: 4px 12px;
  font-size: 12px;
}
.boundary {
  background: #FBE3DD;
  border-left: 4px solid #F27059;
  color: #7A3226;
  border-radius: 10px;
  padding: 12px 16px;
  font-size: 13px;
  line-height: 1.65;
  margin-top: 10px;
}
.run-note {
  color: #667085;
  font-size: 12px;
  line-height: 1.7;
}
footer {
  display: none !important;
}
"""

HEADER_HTML = """
<div class="hero">
  <div class="eyebrow">FASHION INTELLIGENCE · COURSE DEMO</div>
  <h1>时尚图像服装检测与解析</h1>
  <p>上传一张时尚图片，查看检测框、人体掩码、上身/下身估计区与主色统计。所有结果均由本地预训练模型实时生成。</p>
  <div class="chips">
    <span class="chip">Faster R-CNN</span>
    <span class="chip">DeepLabV3</span>
    <span class="chip">CPU / CUDA 自动切换</span>
    <span class="chip">结果可下载</span>
  </div>
</div>
"""

BOUNDARY_HTML = """
<div class="boundary">
  <b>边界说明：</b>DeepLabV3 预训练权重只输出 person 类；这里的“上身/下身”是由掩码外接框按比例得到的几何估计，不是服装部件语义分割。主色统计也可能混入皮肤、头发与背景。
</div>
"""


def parse_args():
    parser = argparse.ArgumentParser(description="Launch the Gradio web demo.")
    parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860).")
    parser.add_argument("--share", action="store_true", help="Create a temporary public Gradio share link.")
    parser.add_argument("--inbrowser", action="store_true", help="Open the default browser automatically.")
    parser.add_argument("--device", default="auto", help="auto / cpu / cuda.")
    return parser.parse_args()


def main():
    args = parse_args()
    print("Loading pretrained models (the first run may download weights)...")
    bundle = ensure_models(args.device)
    print(f"Models ready on device: {bundle.device}")
    WEB_OUTPUTS.mkdir(parents=True, exist_ok=True)

    # Start with a real processed example so the page is useful immediately.
    initial = run_demo(str(EXAMPLE_IMAGES[0]), 0.5, 0.55, True)

    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.orange,
        neutral_hue=gr.themes.colors.slate,
    )

    with gr.Blocks(title="时尚图像服装检测与解析演示系统", analytics_enabled=False) as demo:
        gr.HTML(HEADER_HTML)
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=360):
                image_input = gr.Image(
                    value=str(EXAMPLE_IMAGES[0]),
                    type="pil",
                    label="上传一张时尚图片",
                    sources=["upload", "clipboard"],
                    height=430,
                    format="jpeg",
                )
                with gr.Row():
                    score_slider = gr.Slider(
                        minimum=0.1, maximum=0.95, value=0.5, step=0.05,
                        label="检测分数阈值",
                        info="越低越容易检出，也越可能误检",
                    )
                    split_slider = gr.Slider(
                        minimum=0.30, maximum=0.75, value=0.55, step=0.01,
                        label="上身/下身分界比例",
                        info="距掩码外接框顶部的高度比例",
                    )
                relevant_checkbox = gr.Checkbox(
                    value=True,
                    label="只保留时尚相关类别（person / tie / backpack / handbag / suitcase）",
                )
                with gr.Row():
                    run_button = gr.Button("开始解析", variant="primary", scale=2)
                gr.Examples(
                    examples=[[str(path)] for path in EXAMPLE_IMAGES],
                    inputs=image_input,
                    label="示例图片（点击载入，再点“开始解析”）",
                    examples_per_page=5,
                )
                gr.HTML(
                    '<div class="run-note">模型已缓存到本机时，每张图约 4 秒完成检测、分割和可视化。下载文件保存在项目目录的 web_outputs/ 下。</div>'
                )
            with gr.Column(scale=7, min_width=500):
                summary = gr.Markdown(value=initial[0])
                with gr.Tabs():
                    with gr.Tab("融合结果"):
                        fusion_output = gr.Image(
                            value=initial[1], label="检测框 + 掩码 + 区域估计",
                            type="filepath", format="jpeg", height=500,
                            buttons=["download", "fullscreen"],
                        )
                    with gr.Tab("2×2 对比面板"):
                        panel_output = gr.Image(
                            value=initial[2], label="原图 / 检测 / 分割 / 融合",
                            type="filepath", format="jpeg", height=620,
                            buttons=["download", "fullscreen"],
                        )
                    with gr.Tab("检测与分割"):
                        with gr.Row():
                            detection_output = gr.Image(
                                value=initial[3], label="目标检测（Faster R-CNN）",
                                type="filepath", format="jpeg", height=470,
                            )
                            segmentation_output = gr.Image(
                                value=initial[4], label="语义分割（DeepLabV3）",
                                type="filepath", format="jpeg", height=470,
                            )
                    with gr.Tab("JSON 元数据"):
                        json_output = gr.JSON(value=initial[5], label="结构化结果")
                    with gr.Tab("下载结果文件"):
                        files_output = gr.File(
                            value=initial[6], label="融合图 / 对比面板 / JSON",
                            file_count="multiple",
                        )
                gr.HTML(BOUNDARY_HTML)
        run_button.click(
            fn=run_demo,
            inputs=[image_input, score_slider, split_slider, relevant_checkbox],
            outputs=[
                summary, fusion_output, panel_output, detection_output,
                segmentation_output, json_output, files_output,
            ],
            api_name="parse",
        )

    demo.queue(default_concurrency_limit=1)
    print("Open the web demo at: http://127.0.0.1:%d" % args.port)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=args.inbrowser,
        show_error=True,
        theme=theme,
        css=CSS,
        allowed_paths=[str(EXAMPLES_DIR), str(WEB_OUTPUTS)],
    )


if __name__ == "__main__":
    main()
