# 时尚图像服装检测与解析演示系统

> 《时尚智能》课程论文配套项目 · 基于 torchvision 预训练模型的轻量级演示系统

输入一张时尚图片，系统同时完成 **人物/配饰检测** 与 **人体前景分割**，再把检测框、分割区域、主色统计和元数据融合为可视化的结果。项目提供命令行批量处理、Gradio Web 交互界面以及 Python / Notebook 内嵌可视化，不训练新模型，重点是把课堂上的 Faster R-CNN、DeepLabV3 与 PyTorch 示例整合成一个可复现、可演示、可分析的完整系统。

![批量演示结果](results/gallery.jpg)

## 功能特点

- **双分支预训练推理**：Faster R-CNN（ResNet-50-FPN，COCO 预训练）负责检测；DeepLabV3（ResNet-50，PASCAL VOC 预训练）负责逐像素人体前景分割。
- **口罩式区域估计**：在人体掩码外接框内按几何比例划分“上身估计区 / 下身估计区”，并用不同颜色叠加；这是课程演示用的近似，不是细粒度服装部件解析。
- **服装主色统计**：对上/下身区域做确定性的 k-means 颜色聚类，输出主色名称、十六进制颜色与占比，写入 JSON。
- **多层次可视化**：单张融合图、2×2 对比面板（原图 / 检测 / 分割 / 融合）、批量总览画廊。
- **可批量运行**：支持单图或整目录处理，自动生成 `result.jpg`、`panel.jpg`、`*.json` 与 `gallery.jpg`。
- **Web 可视化界面**：Gradio 页面支持上传/示例图片、阈值滑杆、分割比例滑杆、结果切换和文件下载。
- **代码内嵌可视化**：`show_demo()` 函数和 `demo_inline.py` 可在 Python / Jupyter 中直接显示 2×2 结果图，不依赖网页。
- **CPU 可运行**：无需 GPU 即可完成 5 张图片的演示；有 CUDA 时会自动切换。

## 演示结果

在 Intel Core i5-14500HX（20 线程）、PyTorch 2.15.0+cpu 环境下运行 5 张示例图得到：

| 图片 | 检测框数量 | 人体掩码占比 | 掩码平均置信度 | 单张总耗时 (s) |
| --- | ---: | ---: | ---: | ---: |
| `01_urban_leather.jpg` | 1 | 12.8% | 0.949 | 4.33 |
| `02_studio_leather.jpg` | 1 | 37.7% | 0.956 | 4.03 |
| `03_green_coat.jpg` | 1 | 29.9% | 0.823 | 3.79 |
| `04_flowing_gown.jpg` | 4 | 30.2% | 0.858 | 3.77 |
| `05_outdoor_style.jpg` | 1 | 17.5% | 0.959 | 3.99 |

其中 04 号图片出现 4 个重叠的人物框，说明通用检测器在人物占画面主体、背景织物与服装颜色接近时会产生重复响应；本文保留原始模型输出作为失败案例分析。

![对比面板示例](results/02_studio_leather_panel.jpg)

## 方法概述

```text
输入图像
   ├─ Faster R-CNN ──► 检测框 / 类别 / 分数 ─────────┐
   └─ DeepLabV3   ──► person 掩码 ──► 上/下身区域估计 ─┼─► 融合可视化 + JSON
                                                     └─► 主色统计
```

1. 读取 RGB 图像，按各自权重自带的 transform 预处理。
2. Faster R-CNN 输出 COCO 类别的框、标签和分数；默认只保留 `person / tie / backpack / handbag / suitcase` 五个与时尚场景相关的类别（`--all-classes` 可查看全部类别）。
3. DeepLabV3 输出 21 类 PASCAL VOC 语义分割，取其中的 `person` 类作为人体掩码。
4. 对掩码外接框去掉头部 10%、脚部 5%，以 55% 处为界估计上身/下身区域，并分别做 k-means 主色统计。
5. 用 PIL 绘制检测框、半透明区域掩码、图例和文字，输出多层级结果文件。

更详细的公式、流程与结果分析见配套课程论文《基于预训练模型的时尚图像服装检测与解析演示系统》。

## 环境要求

- Python 3.10 及以上（Web 界面依赖 Gradio 6；仅命令行或代码内嵌模式 Python 3.9+ 也可），已在 Python 3.11 测试
- PyTorch 2.0+ / torchvision 0.15+
- NumPy、Pillow、Matplotlib（代码内嵌可视化需要）
- Gradio 6+（仅 Web 界面需要）
- 操作系统：Windows 10/11、Linux 或 macOS 均可；中文字体用于结果图上的中文标注，找不到时会回退到 Pillow 默认字体

本机实测版本：Python 3.11、torch 2.15.0+cpu、torchvision 0.29.2+cpu、NumPy 2.4.6、Pillow 10.0.1、Matplotlib 3.10.9、Gradio 6.33.0。

## 安装

```bash
git clone <your-repo-url>
cd fashion-vision-demo
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

如果只想安装 CPU 版 PyTorch，可以先执行：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy Pillow matplotlib
# 如需运行 Web 界面，再安装 Gradio
pip install "gradio>=6.0"
```

> 只跑命令行时，安装 `torch`、`torchvision`、`numpy`、`Pillow` 即可；代码内嵌可视化还需要 `matplotlib`，Web 界面还需要 `gradio`。`requirements.txt` 已包含全部依赖，直接执行 `pip install -r requirements.txt` 最省事。

### 预训练权重

首次运行会自动从 PyTorch 官方地址下载并缓存：

- `fasterrcnn_resnet50_fpn_coco-258fb6c6.pth`（约 160 MB）
- `deeplabv3_resnet50_coco-cd0a2569.pth`（约 161 MB）

缓存目录为 `~/.cache/torch/hub/checkpoints`（Windows 为 `C:\Users\<用户名>\.cache\torch\hub\checkpoints`）。下载完成后即可离线运行。

## Web 可视化界面（Gradio）

![Web 可视化界面](assets/web_demo_screenshot.png)

推荐用 Web 界面进行课堂演示：

```bash
python app.py
# 然后在浏览器打开 http://127.0.0.1:7860
```

Windows 下也可以双击项目根目录的 `run_web_demo.bat`。

- 首次打开页面会自动载入 01 号示例图并生成一次结果，便于确认环境正常。
- 支持上传图片、粘贴图片，或点击 5 张示例图片载入。
- 可以调整检测分数阈值、上身/下身分界比例，以及是否只保留时尚相关类别。
- 右侧可以切换融合结果、2×2 对比面板、检测/分割、JSON 元数据和结果文件下载。
- 结果文件保存在 `web_outputs/`（该目录已加入 `.gitignore`）。
- 如果只需要命令行流程，可跳过 Gradio 相关功能，直接执行下面的命令。

常用启动参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--host` | `127.0.0.1` | 监听地址；需要局域网访问时可改为 `0.0.0.0` |
| `--port` | `7860` | 端口 |
| `--device` | `auto` | `auto` / `cpu` / `cuda` |
| `--share` | 关闭 | 生成临时 Gradio 公网分享链接（需要网络） |
| `--inbrowser` | 关闭 | 启动后自动打开默认浏览器 |

## 在代码 / Notebook 中直接可视化

![代码内直接可视化示例](assets/inline_demo_example.png)

如果不想打开网页，可以在 Python 或 Jupyter 中直接显示 2×2 对比图：

```python
from demo_inline import show_demo

result = show_demo("examples/03_green_coat.jpg", device="cpu")
result["detections"]     # 检测框、类别、分数
result["mask_ratio"]     # 掩码占比
result["analysis"]       # 上下身区域主色
```

Jupyter 通常会自动把 Matplotlib 图显示在单元格下方；如果图形没有内嵌，先执行 `%matplotlib inline`。命令行同样可以使用：

```bash
python demo_inline.py --input examples/03_green_coat.jpg
# 只保存图片、不弹出 Matplotlib 窗口
python demo_inline.py --input examples/03_green_coat.jpg --no-show
```

- 默认把图保存为 `inline_figures/<图片名>_inline.png`（已加入 `.gitignore`）。
- 第一次调用会加载模型，后续调用会复用缓存；`--device` 支持 `auto` / `cpu` / `cuda`。
- `show_demo()` 只依赖 torch、torchvision、NumPy、Pillow 和 Matplotlib，不需要 Gradio；如果环境已经能运行命令行，通常只需补装 Matplotlib。

## 命令行演示

处理 `examples/` 中全部图片：

```bash
python fashion_demo.py --input examples --output results --device cpu
```

处理单张图片并降低置信度阈值：

```bash
python fashion_demo.py --input examples/03_green_coat.jpg --output results --score-threshold 0.5 --device auto
```

也可以当作模块运行：

```bash
python -m src.fashion_demo --input examples --output results
```

### 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--input` | `examples` | 单张图片或图片目录 |
| `--output` | `results` | 输出目录 |
| `--score-threshold` | `0.5` | 检测分数阈值 |
| `--split-ratio` | `0.55` | 人体外接框内上身/下身划分比例 |
| `--max-objects` | `20` | 单图最多保留的检测框数 |
| `--device` | `auto` | `auto` / `cpu` / `cuda` |
| `--all-classes` | 关闭 | 显示全部 COCO 类别，而非只显示时尚相关类别 |
| `--no-panel` | 关闭 | 不生成 2×2 对比面板 |
| `--no-json` | 关闭 | 不生成 JSON 元数据 |
| `--no-gallery` | 关闭 | 不生成批量总览图 |
| `--quiet` | 关闭 | 减少终端输出 |

## 输出说明

```text
results/
├─ 01_urban_leather_result.jpg    # 检测框 + 人体掩码 + 图例的融合结果
├─ 01_urban_leather_panel.jpg     # 原图 / 检测 / 分割 / 融合的 2×2 对比面板
├─ 01_urban_leather.json          # 检测框、分数、掩码占比、主色与耗时
├─ ...
└─ gallery.jpg                    # 批量运行时的总览图
```

JSON 字段包括：`image_size`、`detections`、`segmentation`、`analysis`、`timings_seconds`、`outputs` 等。`analysis.upper.dominant_colors` 与 `analysis.lower.dominant_colors` 对应上身/下身估计区的主色。

## 项目结构

```text
fashion-vision-demo/
├─ app.py                          # Gradio Web 可视化界面入口
├─ demo_inline.py                  # Python / Notebook 内嵌可视化入口
├─ fashion_demo.py                 # 命令行入口
├─ run_web_demo.bat                # Windows 下启动 Web 界面的快捷脚本
├─ requirements.txt
├─ README.md
├─ LICENSE
├─ assets/                         # 系统流程图、Web 界面截图等素材
├─ examples/                       # 5 张示例服装图片 + SOURCES.md
├─ results/                        # 已运行的示例结果（可直接查看）
├─ tools/                          # 生成流程图的辅助脚本
└─ src/
   └─ fashion_demo/
      ├─ models.py                # 模型加载与推理
      ├─ analysis.py              # 掩码几何、区域划分、主色统计
      ├─ visualize.py             # 检测框、掩码、面板、画廊
      └─ pipeline.py              # 批处理管线与 CLI
```

## 结果怎么读

![系统流程图](assets/system_pipeline.png)

- **红色框 / 标签**：Faster R-CNN 的人物检测框与分数（其他配饰类别使用不同颜色）。
- **蓝绿色图例 / 掩码**：DeepLabV3 的人物前景区域。
- **珊瑚色与蓝色区域**：由人体掩码外接框按高度比例切分出的上身/下身估计区，不是模型预测的服装类别。
- **主色统计**：k-means 对区域内 RGB 像素聚类，输出比例最高的若干颜色；皮肤、头发与背景也会进入统计，因此只能作为辅助信息。

## 已知限制

1. **类别体系与任务不完全匹配**：Faster R-CNN 使用 COCO 80 类，没有“连衣裙 / 衬衫 / 鞋”等服装类别，默认仅保留人物和少量配饰；DeepLabV3 使用 PASCAL VOC 21 类，只能分割出 `person`，无法区分上衣、裤装、裙装、鞋、包等部件。
2. **上/下身区域是几何估计**：比例固定为 55%，没有使用人体姿态关键点或人体解析模型；对坐姿、半身照、超长外套等情况会出现明显偏差。
3. **掩码可能包含非服装区域**：`person` 掩码覆盖皮肤、头发、手、鞋以及部分随身物品，主色统计会被这些区域影响。
4. **重复检测框**：04 号图片出现多个重叠人物框，本仓库保留原始输出以便分析模型行为，没有额外加严 NMS。
5. **没有定量标注**：示例未提供人工标注，结果分析以定性观察和耗时统计为主；正式评估需在 Fashionpedia、DeepFashion2、ModaNet 等数据集上计算 mAP / mIoU。
6. **速度**：CPU 单图约 4 秒，可用于课程演示，但达不到实时交互要求。

## 可改进方向

- 换用 Fashionpedia / DeepFashion2 / ModaNet 上训练的检测与人体解析模型（如 Mask R-CNN、SegFormer 人体解析）。
- 用姿态关键点定位腰线，替代固定 55% 的几何切分。
- 引入零样本检测或开放词汇模型（如 Grounding DINO / OWL-ViT），支持“红色连衣裙”“白色球鞋”等文本查询。
- 增加属性分类头（颜色、图案、材质、风格），并在现有 Gradio 界面上加入批量上传、历史记录和属性筛选。
- 使用 ONNX / TensorRT / 半精度量化降低推理延迟。

## 发布到 GitHub

本项目已按公开仓库结构整理，但**公开仓库链接需要由作者本人创建**。推荐步骤：

1. 在 GitHub 新建一个 **Public** 仓库，例如 `fashion-vision-demo`，不要勾选初始化 README。
2. 在本目录执行：

```bash
git init
git add .
git commit -m "feat: add fashion detection and parsing demo"
git branch -M main
git remote add origin https://github.com/<your-account>/fashion-vision-demo.git
git push -u origin main
```

3. 把仓库 URL 补到课程论文、PPT 和本 README 的课程提交信息中。

## 图片与授权

- 代码采用 [MIT License](LICENSE)。
- 示例图片来自 Pexels，遵循 [Pexels License](https://www.pexels.com/license/)，摄影者与原始页面见 [examples/SOURCES.md](examples/SOURCES.md)。
- 预训练权重来自 torchvision 官方模型库，遵循其各自的开源许可。

## 参考

- torchvision 模型文档：<https://pytorch.org/vision/stable/models.html>
- Faster R-CNN 论文：<https://arxiv.org/abs/1506.01497>
- DeepLabV3 论文：<https://arxiv.org/abs/1706.05587>
