"""Generate the system architecture figure used in the report and slides."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC"]
plt.rcParams["axes.unicode_minus"] = False

INK = "#1C2436"
PAPER = "#F7F4EF"
CORAL = "#F27059"
BLUE = "#3A7BD5"
GREEN = "#2EA082"
YELLOW = "#F5BE46"
VIOLET = "#7C5CFF"


def box(ax, x, y, w, h, title, subtitle, color, title_size=15, subtitle_size=10.5):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.35,rounding_size=1.6",
        linewidth=0, facecolor="white", edgecolor="none", zorder=2,
        path_effects=[],
    )
    ax.add_patch(patch)
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.6",
            linewidth=2.2, facecolor="white", edgecolor=color, zorder=3,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.6, y + h - 1.55), 3.0, 0.55,
            boxstyle="round,pad=0.1,rounding_size=0.2",
            linewidth=0, facecolor=color, zorder=4,
        )
    )
    ax.text(x + w / 2, y + h * 0.60, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold", color=INK, zorder=5)
    ax.text(x + w / 2, y + h * 0.27, subtitle, ha="center", va="center",
            fontsize=subtitle_size, color="#667085", zorder=5, linespacing=1.5)


def arrow(ax, start, end, color="#98A2B3", rad=0.0):
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle="-|>", mutation_scale=18, linewidth=2.2,
        color=color, connectionstyle=f"arc3,rad={rad}", zorder=1,
    )
    ax.add_patch(arrow)


def main(slide: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.8) if slide else (13.2, 6.8), dpi=300)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 55 if slide else 62)
    ax.axis("off")

    if not slide:
        ax.text(3, 58.5, "系统总体流程（含 YOLO11s 服装检测）", fontsize=25, fontweight="bold", color=INK)
        ax.text(3, 54.4, "统一预处理 → Faster R-CNN / YOLO11s 检测 → 掩码形态学清理 → 关键点腰线与肤色感知主色统计",
                fontsize=12.5, color="#667085")

    # Main boxes
    box(ax, 2, 22, 15, 17, "输入图像", "共享预处理\n短边 520 / 长边 ≤1333", "#667085", 14, 10)
    box(ax, 25, 38, 24, 15, "Faster R-CNN", "ResNet-50 + FPN · COCO\n自适应阈值 + 类内 NMS 0.35", CORAL, 15, 10)
    box(ax, 25, 23, 24, 11, "YOLO11s 服装检测", "Fashionpedia main-27 · 640\n置信度阈值 + NMS", VIOLET, 13.5, 9.5)
    box(ax, 25, 7, 24, 15, "DeepLabV3", "ResNet-50 + ASPP · VOC\nNEAREST 回原图 · 形态学清理", BLUE, 15, 10)
    box(ax, 56, 7, 20, 15, "姿态与主色解析", "MediaPipe 肩/髋腰线\n肤色过滤 · 自适应 K", GREEN, 14, 10)
    box(ax, 56, 38, 20, 15, "融合可视化", "人物/服装/配饰角色 · 腰线\n图例、标签与对比面板", YELLOW, 14, 10)
    box(ax, 83, 22, 14, 17, "结果输出", "result.jpg\npanel.jpg\nJSON 元数据", "#6A5ACD", 14, 10)

    # Arrows
    arrow(ax, (17.5, 31), (24.5, 44), color=CORAL)
    arrow(ax, (17.5, 30), (24.5, 28.5), color=VIOLET)
    arrow(ax, (17.5, 30), (24.5, 16), color=BLUE)
    arrow(ax, (50, 45.5), (55.5, 45.5), color=CORAL)
    arrow(ax, (50, 29), (55.5, 41), color=VIOLET, rad=0.12)
    arrow(ax, (50, 14.5), (55.5, 14.5), color=BLUE)
    arrow(ax, (77, 16), (88, 21.5), color=GREEN)
    arrow(ax, (66, 22.8), (66, 37.5), color=GREEN)
    arrow(ax, (76, 45.5), (82.5, 32), color=YELLOW)

    # Stage labels
    ax.text(3, 12.5, "① 读取图像", fontsize=11, color="#667085")
    ax.text(25, 3.2, "② 统一输入，多模型推理", fontsize=11, color="#667085")
    ax.text(55, 3.2, "③ 关键点腰线、肤色过滤与自适应 K 主色", fontsize=11, color="#667085")
    ax.text(83, 12.5, "④ 保存与复盘", fontsize=11, color="#667085")

    fig.tight_layout(pad=0.5)
    output = Path(__file__).resolve().parent.parent / "assets" / (
        "system_pipeline_slide.png" if slide else "system_pipeline.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main(False)
    main(True)
