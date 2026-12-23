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

from src.fashion_demo.analyzer import (
    AnalysisCache,
    AnalysisSettings,
    analyze_image,
    build_record,
)
from src.fashion_demo.models import load_models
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
_ANALYSIS_CACHE = AnalysisCache(max_entries=6)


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

    def detection_prefix(role: str | None) -> str:
        if role == "accessory":
            return "配饰·"
        if role == "garment":
            return "服装·"
        return ""

    if detections:
        shown = "、".join(
            f"{detection_prefix(item.get('role'))}{item['label_zh']} {item['score']:.3f}"
            for item in detections[:6]
        )
        if len(detections) > 6:
            shown += f" 等 {len(detections)} 个"
    else:
        shown = "未检测到时尚相关目标"

    seg = record["segmentation"]
    analysis = record["analysis"]
    has_mask = seg["mask_ratio"] > 0
    if has_mask:
        processing = seg.get("processing", {})
        cleanup = "已做闭运算 + 空洞填充 + 开运算 + 最大连通域" if processing.get("morphology_applied") else "未做掩码形态学清理"
        mask_line = (
            f"掩码占比 **{seg['mask_ratio'] * 100:.1f}%**，"
            f"掩码平均置信度 **{seg['mask_confidence']:.3f}**；{cleanup}"
        )
        upper = analysis["upper"]
        lower = analysis["lower"]
        upper_colors = color_text(upper["dominant_colors"])
        lower_colors = color_text(lower["dominant_colors"])
        skin = analysis.get("skin_filter", {})
        skin_note = (
            f"肤色过滤已启用（上区剔除 {upper.get('skin_removed_ratio', 0) * 100:.1f}%，"
            f"下区剔除 {lower.get('skin_removed_ratio', 0) * 100:.1f}%）"
            if skin.get("enabled")
            else f"肤色过滤未启用（{skin.get('reason', '无可靠人脸/姿态范围')}）"
        )
        region_lines = [
            f"- **上身估计区主色（自适应 K={upper.get('k', 0)}）**：{upper_colors}",
            f"- **下身估计区主色（自适应 K={lower.get('k', 0)}）**：{lower_colors}",
            f"- **颜色统计**：{skin_note}；统计范围仅限 person 掩码内。",
        ]
        if analysis.get("pose_used"):
            region_lines.append(
                f"- **上下身划分**：MediaPipe 肩/髋关键点（髋线 y={analysis.get('split_y')}，"
                f"有效分界比例 {analysis.get('effective_split_ratio')}）"
            )
        else:
            region_lines.append(
                f"- **上下身划分**：关键点不可用，回退固定 {analysis.get('split_ratio', 0.55) * 100:.0f}% 几何分界"
            )
    else:
        mask_line = "未分割到 person 掩码"
        region_lines = ["- 未生成区域颜色统计（掩码为空）"]

    timings = record["timings_seconds"]
    cached_parts = []
    if timings.get("inference_cached"):
        cached_parts.append("检测/分割")
    if timings.get("garment_cached"):
        cached_parts.append("服装检测")
    if timings.get("pose_cached"):
        cached_parts.append("关键点")
    cache_note = f"；复用缓存：{'、'.join(cached_parts)}" if cached_parts else ""
    elapsed = timings["total"]
    garment_model = record.get("models", {}).get("garment_detector")
    garment_note = "YOLO11s（Fashionpedia 27 类）" if garment_model else "未加载（仅 Faster R-CNN）"
    dedup_enabled = bool(record.get("settings", {}).get("dedup_cross_model"))
    dedup_note = "开启（重叠时保留 YOLO 框）" if dedup_enabled and garment_model else "关闭"
    return "\n".join(
        [
            "### 本次解析摘要",
            f"- **检测结果**：{len(detections)} 个目标；{shown}",
            f"- **服装检测模型**：{garment_note}",
            f"- **跨模型去重**：{dedup_note}",
            f"- **分割结果**：{mask_line}",
            *region_lines,
            f"- **处理耗时**：{elapsed:.2f} s（设备：{device.upper()}{cache_note}）",
        ]
    )


def run_demo(
    image,
    score_threshold: float,
    adaptive_ratio: float,
    nms_iou: float,
    accessory_threshold: float,
    split_ratio: float,
    adaptive_score: bool,
    relevant_only: bool,
    use_pose: bool,
    use_skin_filter: bool,
    use_garment: bool = True,
    garment_threshold: float = 0.25,
    dedup_cross_model: bool = True,
):
    """Handle one Gradio request: cached inference, analysis, saving and UI outputs."""
    if image is None:
        raise gr.Error("请先上传一张时尚图片，或点击下方示例图片。")
    source_path = None
    try:
        if isinstance(image, (str, Path)):
            source_path = str(image)
            pil_image = Image.open(image)
        else:
            pil_image = image
        pil_image = pil_image.convert("RGB")
    except Exception as exc:
        raise gr.Error(f"图片读取失败：{exc}") from exc

    score_threshold = float(min(max(score_threshold, 0.1), 0.95))
    adaptive_ratio = float(min(max(adaptive_ratio, 0.4), 0.95))
    nms_iou = float(min(max(nms_iou, 0.1), 0.9))
    accessory_threshold = float(min(max(accessory_threshold, 0.1), 0.95))
    split_ratio = float(min(max(split_ratio, 0.30), 0.75))
    garment_threshold = float(min(max(garment_threshold, 0.05), 0.95))

    settings = AnalysisSettings(
        score_threshold=score_threshold,
        adaptive_score=bool(adaptive_score),
        adaptive_ratio=adaptive_ratio,
        accessory_threshold=accessory_threshold,
        nms_iou=nms_iou,
        relevant_only=bool(relevant_only),
        max_objects=20,
        use_pose=bool(use_pose),
        use_skin_filter=bool(use_skin_filter),
        split_ratio=split_ratio,
        use_garment=bool(use_garment),
        garment_threshold=garment_threshold,
        dedup_cross_model=bool(dedup_cross_model),
    )
    bundle = ensure_models()
    started = time.perf_counter()
    with _INFERENCE_LOCK:
        result = analyze_image(bundle, pil_image, settings, cache=_ANALYSIS_CACHE)
        mask = result.segmentation["mask"]
        has_mask = bool(mask.any())

        t0 = time.perf_counter()
        detection_image = render_result(
            pil_image, result.detections, mask=None, show_boxes=True, show_mask=False
        )
        segmentation_image = render_result(
            pil_image,
            detections=None,
            mask=mask,
            split_ratio=split_ratio,
            show_boxes=False,
            show_mask=has_mask,
            analysis=result.analysis,
        )
        fusion_image = render_result(
            pil_image,
            result.detections,
            mask=mask,
            split_ratio=split_ratio,
            show_boxes=True,
            show_mask=has_mask,
            analysis=result.analysis,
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

    outputs = {
        "detection": str(detection_path),
        "segmentation": str(segmentation_path),
        "result": str(fusion_path),
        "panel": str(panel_path),
        "json": str(json_path),
    }
    image_name = Path(source_path).name if source_path else "上传图片"
    record = build_record(
        result,
        image_name=image_name,
        image_path=source_path or "",
        outputs=outputs,
        extra_timings={"visualization": round(t_visualization, 3), "total": round(time.perf_counter() - started, 3)},
    )
    json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    prune_outputs()
    summary = build_summary(record, result.device)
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
  <p>上传一张时尚图片，查看人物/配饰框、YOLO11s 服装类别检测、人体掩码、关键点腰线、上身/下身估计区与主色统计。所有结果均由本地模型实时生成。</p>
  <div class="chips">
    <span class="chip">Faster R-CNN</span>
    <span class="chip">YOLO11s 服装检测</span>
    <span class="chip">DeepLabV3</span>
    <span class="chip">MediaPipe Pose</span>
    <span class="chip">自适应阈值 + NMS</span>
    <span class="chip">CPU / CUDA 自动切换</span>
    <span class="chip">结果可下载</span>
  </div>
</div>
"""

BOUNDARY_HTML = """
<div class="boundary">
  <b>边界说明：</b>服装类别（上衣/裤装/裙装/鞋包等 27 类）由 Fashionpedia 微调的 YOLO11s 检测器输出；人物框仍来自 Faster R-CNN。DeepLabV3 预训练权重只输出 person 类，上/下身优先用 MediaPipe 肩点/髋点关键点划分，关键点不可用时才回退固定比例。它不是服装部件语义分割。主色统计在 person 掩码内排除脸部与四肢的肤色像素；肤色过滤是启发式方法，在极端光线或肤色样衣物上仍可能有误差。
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
    initial = run_demo(str(EXAMPLE_IMAGES[0]), 0.4, 0.7, 0.35, 0.5, 0.55, True, True, True, True, True, 0.25, True)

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
                        minimum=0.1, maximum=0.9, value=0.4, step=0.05,
                        label="Faster R-CNN 分数下限",
                        info="自适应阈值取 max(本类最高分 × 比例, 下限)",
                    )
                    split_slider = gr.Slider(
                        minimum=0.30, maximum=0.75, value=0.55, step=0.01,
                        label="分界比例（关键点回退）",
                        info="仅在肩/髋关键点不可用时使用",
                    )
                relevant_checkbox = gr.Checkbox(
                    value=True,
                    label="只保留 COCO 时尚类别（人物 / tie·backpack·handbag·suitcase）",
                )
                with gr.Row():
                    garment_checkbox = gr.Checkbox(
                        value=True,
                        label="启用 YOLO11s 服装检测（27 类）",
                    )
                    garment_slider = gr.Slider(
                        minimum=0.10, maximum=0.90, value=0.25, step=0.05,
                        label="服装检测分数下限",
                        info="YOLO11s 的置信度阈值",
                    )
                with gr.Accordion("高级参数（自适应阈值 / NMS / 关键点 / 肤色）", open=False):
                    with gr.Row():
                        adaptive_ratio = gr.Slider(
                            minimum=0.5, maximum=0.95, value=0.7, step=0.05,
                            label="自适应阈值比例",
                            info="阈值 = max(比例 × 本类最高分, 下限)",
                        )
                        nms_slider = gr.Slider(
                            minimum=0.20, maximum=0.60, value=0.35, step=0.05,
                            label="Faster R-CNN NMS IoU",
                            info="越低越严格，用于去除同一目标的重叠框",
                        )
                    with gr.Row():
                        accessory_slider = gr.Slider(
                            minimum=0.20, maximum=0.90, value=0.5, step=0.05,
                            label="旧配饰分数下限",
                            info="tie / backpack / handbag / suitcase 单独计算，避免被人物最高分压掉",
                        )
                        adaptive_checkbox = gr.Checkbox(
                            value=True,
                            label="启用自适应阈值",
                        )
                    with gr.Row():
                        use_pose_checkbox = gr.Checkbox(
                            value=True,
                            label="使用 MediaPipe 肩/髋关键点腰线",
                        )
                        use_skin_checkbox = gr.Checkbox(
                            value=True,
                            label="统计主色前过滤脸部/四肢肤色",
                        )
                    dedup_checkbox = gr.Checkbox(
                        value=True,
                        label="跨模型去重：旧配饰框与 YOLO 框重叠时保留 YOLO 框",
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
                    '<div class="run-note">Faster R-CNN 提供人物/旧配饰框，YOLO11s 提供 27 类服装/时尚配饰框，DeepLabV3 + MediaPipe 提供人体掩码、关键点腰线和主色统计。模型已缓存时通常 3–5 秒完成一张图（GPU 会更快）；首次运行会额外加载 MediaPipe 模型。重复调整参数会复用同一张图的检测/分割、YOLO 服装检测和关键点缓存。下载文件保存在 web_outputs/ 下。</div>'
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
                                value=initial[3], label="目标检测（Faster R-CNN + YOLO11s）",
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
            inputs=[
                image_input, score_slider, adaptive_ratio, nms_slider, accessory_slider,
                split_slider, adaptive_checkbox, relevant_checkbox, use_pose_checkbox,
                use_skin_checkbox, garment_checkbox, garment_slider, dedup_checkbox,
            ],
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
