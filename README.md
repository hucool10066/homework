# 时尚图像服装检测与解析演示系统

> 《时尚智能》课程论文配套项目 · 基于 torchvision / MediaPipe / YOLO11 的轻量级演示系统
>
> 公开仓库：<https://github.com/hucool10066/homework>

输入一张时尚图片，系统完成 **服装/配饰检测**、**人体前景分割**、**姿态关键点腰线估计**、**上身/下身区域主色统计**，并输出融合图、2×2 对比面板与结构化 JSON。检测端由 Faster R-CNN（人物/旧配饰）和 Fashionpedia 微调的 YOLO11s（27 类服装/时尚配饰）组成，另用 DeepLabV3 与 MediaPipe Pose 做人体掩码和区域估计；训练代码与指标见 [training/README.md](training/README.md)。

![批量演示结果](results/gallery.jpg)

## 既有检测/分割优化（8 项）

| # | 优化点 | 实现 |
| --- | --- | --- |
| 1 | 检测分支角色与去重 | `person` 作为主类、`tie / backpack / handbag / suitcase` 作为配饰单独标记；按类别执行 NMS（默认 IoU=0.35） |
| 2 | 自适应阈值 | 每类阈值为 `max(本类最高分 × 0.7, 下限)`；人物下限 0.4、配饰下限 0.5，避免被人物最高分压掉配饰，同时过滤低分冗余框 |
| 3 | 双分支尺度对齐 | 检测与分割共享同一次 resize（默认短边 520、长边 ≤1333）和同一张浮点张量；掩码按原图宽高以 NEAREST 放大并断言形状 |
| 4 | 掩码后处理 | 二值化 → 闭运算 → 填洞 → 开运算 → 最大连通域（OpenCV 优先，SciPy 回退），处理参数写入 JSON |
| 5 | 关键点腰线 | MediaPipe Pose Tasks 取左右髋点中点作为腰线、肩点作为上界；关键点不可靠时回退固定 55% 几何分界 |
| 6 | 颜色统计去皮肤/背景 | 只在 `person 掩码 ∩ 上/下区域` 内统计；以人脸框/人脸关键点与四肢胶囊范围限定皮肤候选区，再用 HSV + YCrCb 阈值与脸部肤色参考过滤；背景已由掩码排除 |
| 7 | 工程优化 | 共享预处理；检测 + 分割放在同一个 `torch.inference_mode()` 中；CUDA 可用时默认 FP16 autocast；Gradio / Notebook 对原始推理和关键点结果做 LRU 缓存 |
| 8 | 可复现 | 固定 Python / NumPy / Torch 随机种子（默认 42）；k-means 固定种子、`n_init=10`；K 在 2–4 中由 silhouette 自适应选择 |

## 本次新增：YOLO11s 服装类别检测已接入

- YOLO11s（COCO 预训练，Fashionpedia 微调）提供 27 个 main apparel 类别：衬衫/上衣/毛衣/开衫/夹克/背心/长裤/短裤/半身裙/大衣/连衣裙/连体衣/披肩，以及眼镜/帽子/头饰/领带/手套/手表/腰带/腿套/连裤袜/袜子/鞋/包/围巾/雨伞。
- 训练数据来自 Fashionpedia 官方标注；1000 张固定留出的官方 val 子集作为测试集（官方 test 标注不公开）。
- 这次训练 5 epochs；1000 张测试集 **mAP50=0.581、mAP50-95=0.468**。权重随仓库提供：`models/fashionpedia_yolo11s.pt`。
- Faster R-CNN 的人物/旧配饰分支仍保留；YOLO 新增的服装/配饰框使用 `role=garment` 或 `accessory`，JSON 中 `models.garment_detector` 记录该模型。
- **跨模型去重**：旧 Faster R-CNN 的 `tie / backpack / handbag / suitcase` 与 YOLO 的同类/包类框（`tie / bag_wallet`）在 IoU ≥ 0.5 时保留 YOLO 框并删除旧框，避免同一目标重复显示；Web、CLI（`--no-dedup`）和 JSON 都记录该开关。
- Web 界面新增“启用 YOLO11s 服装检测”“服装检测分数下限”和“跨模型去重”；CLI 新增 `--no-garment`、`--garment-threshold`、`--garment-iou`、`--no-dedup`、`--dedup-iou`；没有 Ultralytics 时会自动退回原来的 Faster R-CNN 人物/配饰检测。

## 功能特点

- **多模型协同推理**：Faster R-CNN（ResNet-50-FPN，COCO 预训练）负责人物/旧配饰；YOLO11s（Fashionpedia 微调）负责 27 类服装/时尚配饰；DeepLabV3（ResNet-50，PASCAL VOC 预训练）负责逐像素人体前景分割。
- **自适应检测后处理**：Faster R-CNN 按类别计算自适应阈值、执行类内 NMS；人物与旧配饰使用不同分数下限；YOLO11s 使用独立的置信度阈值与 NMS IoU；结果输出 `role=primary/accessory/garment` 字段；旧配饰与 YOLO 同类框执行跨模型去重（保留 YOLO 框）。
- **姿态腰线区域估计**：用 MediaPipe Pose 的左右肩点、左右髋点划分上身/下身；这仍是课程演示用的近似，不是服装部件语义分割。
- **肤色感知的主色统计**：在掩码与区域内排除脸部/四肢的肤色像素后，对剩余像素做自适应 K 的 k-means，输出颜色名称、HEX、RGB 与占比。
- **多层次可视化**：单张融合图、2×2 对比面板（原图 / 检测 / 分割 / 融合）、批量总览画廊。
- **可批量运行与结果缓存**：CLI 支持单图或整目录；Web 与 Notebook 复用同一套分析管线，重复调参时可命中原始推理缓存。
- **Web 可视化界面**：Gradio 页面支持上传/示例图片、自适应阈值比例、NMS、YOLO 服装检测开关与分数下限、角色与关键点开关、结果切换和文件下载。
- **代码内嵌可视化**：`show_demo()` 函数和 `demo_inline.py` 可在 Python / Jupyter 中直接显示 2×2 结果图，不依赖网页。
- **CPU 可运行，CUDA 自动切换**：无需 GPU 即可完成演示；检测/分割在 CUDA 上默认启用 FP16 autocast，YOLO11s 服装检测也支持 GPU 推理（本机 `.venv-train` 已实测）。

## 演示结果

在当前训练/演示环境（Intel Core i5-14500HX、NVIDIA GeForce RTX 4060 Laptop、Python 3.11、PyTorch 2.15.0+cu132、torchvision 0.29.1+cu132、Ultralytics 8.4.254）下，5 张示例图的实测结果如下。检测数量包含 Faster R-CNN 人物框和 YOLO11s 服装/配饰框。

| 图片 | 检测数量 | 最高人物分数 | 人体掩码占比 | 掩码置信度 | 单张总耗时 (s)* |
| --- | ---: | ---: | ---: | ---: | ---: |
| `01_urban_leather.jpg` | 5 | 0.9993 | 13.2% | 0.951 | 4.22 |
| `02_studio_leather.jpg` | 4 | 0.9973 | 37.7% | 0.958 | 1.91 |
| `03_green_coat.jpg` | 5 | 0.9955 | 31.9% | 0.890 | 2.15 |
| `04_flowing_gown.jpg` | 4 | 0.9797 | 30.4% | 0.861 | 1.99 |
| `05_outdoor_style.jpg` | 5 | 0.9997 | 17.5% | 0.960 | 1.76 |

\* CLI 单张总耗时，包含 Faster R-CNN + YOLO11s 检测、分割、关键点、主色统计、可视化与写盘；01 号包含本次进程首次初始化 MediaPipe 模型的开销，约 1 秒。后续 4 张在 GPU 上约 1.8–2.2 秒；系统 Python CPU 环境启用 YOLO 时约 5–6 秒/张，禁用服装检测时约 2.7–4.3 秒/张。Web 演示中，同一张图只调整阈值/NMS/分界比例时，原始推理、YOLO 服装检测与关键点结果命中缓存，只需重新做后处理与主色统计。

与优化前的同一批图片相比：

- **04 号重叠框**：4 个人物框（0.969 / 0.699 / 0.530 / 0.514）→ **1 个人物框**（0.980）。
- **03 号弱响应**：人物最高分 0.758 → **0.996**，掩码平均置信度 0.823 → **0.890**。
- **01 号**：最高分 0.9986 → 0.9993；**05 号**：0.9949 → 0.9997。
- 掩码占比基本稳定（01：12.8%→13.2%，02：37.7%，03：29.9%→31.9%，04：30.2%→30.4%，05：17.5%），说明后处理没有把人体大面积吞掉；分区腰线从固定 55% 改为关键点髋线，头/面部被排除在上身统计之外。

![对比面板示例](results/02_studio_leather_panel.jpg)

## 方法概述

![系统流程图](assets/system_pipeline.png)

```text
输入图像
   ├─ 共享预处理：短边 520 / 长边 ≤1333，一次 resize ─┬─► Faster R-CNN ─► 自适应阈值 + 类内 NMS ─► 人物/旧配饰
   │                                                  ├─► YOLO11s      ─► 27 类服装/时尚配饰（640 输入）
   │                                                  └─► DeepLabV3   ─► person 掩码（NEAREST 回原图）
   │                                                                      └─► 闭运算 → 填洞 → 开运算 → 最大连通域
   └─ MediaPipe Pose / Face ─► 肩/髋腰线 + 脸部/四肢皮肤候选区
                                                     ↓
                      上/下身区域 ∩ person 掩码 ∩ ¬皮肤 ─► 自适应 K 的 k-means 主色统计
                                                     ↓
                                   融合可视化 + JSON 元数据
```

1. 读取 RGB 图像，统一缩放到短边 520、长边不超过 1333 的浮点张量；两分支共享这次缩放，分别使用自己的 ImageNet 均值/方差归一化。默认短边 520 与 DeepLabV3 常用输入尺度接近，同时可减少检测端的冗余计算；若更看重小人物检测，可用 `--input-short-side 640` 或更高值。
2. Faster R-CNN 输出 COCO 类别的框、标签和分数；默认只保留 `person / tie / backpack / handbag / suitcase` 五个与时尚场景相关的类别（`--all-classes` 可查看全部类别）。同时 YOLO11s 独立在 640 输入上检测 27 个 Fashionpedia 主类别，使用置信度阈值 `--garment-threshold` 与 IoU `--garment-iou`。两路检测按分数合并，并限制最多保留 `--max-objects` 个框。
3. 对 Faster R-CNN 的每个类别计算 `max(ratio × 本类最高分, 类下限)`，再按类别执行 NMS，输出带 `role`（primary / accessory / other）的目标；YOLO 的服装/配饰框输出 `role=garment/accessory`。
4. DeepLabV3 输出 21 类 PASCAL VOC 语义分割，取其中的 `person` 类；以 NEAREST 放大回原图，再做掩码闭运算、填洞、开运算和最大连通域筛选。
5. MediaPipe Pose Tasks 取左右髋点 mid-y 作为腰线、肩点作为上半区上界；若关键点缺失或位置不合理，回退到掩码外接框 + 固定 55% 分界。
6. 使用人脸框/人脸关键点、四肢关键点胶囊范围、HSV 与 YCrCb 阈值、脸部肤色参考，近似估计皮肤像素；只在掩码内的非皮肤像素上做 k-means。
7. k-means 的 K 在 2–4 中由 silhouette 选择，固定随机种子、至少 10 次初始化；输出主色名称、HEX、RGB 与占比。
8. 最后用 PIL 绘制检测框、角色标签、半透明区域、腰线、图例和对比面板，并输出 JSON。

更详细的公式、流程与结果分析见配套课程论文《基于预训练模型的时尚图像服装检测与解析演示系统》。

## 环境要求

- Python 3.10 及以上（Web 界面依赖 Gradio 6；仅命令行或代码内嵌模式 Python 3.9+ 也可），已在 Python 3.11 测试
- PyTorch 2.0+ / torchvision 0.15+；Ultralytics 8.4+（用于 YOLO11s 服装检测）
- NumPy、Pillow、Matplotlib、SciPy、OpenCV（`opencv-contrib-python`）
- MediaPipe Tasks（0.10.35 测试）及其随项目提供的 pose/face 模型文件
- Gradio 6+（仅 Web 界面需要）
- 操作系统：Windows 10/11、Linux 或 macOS 均可；中文字体用于结果图上的中文标注，找不到时会回退到 Pillow 默认字体

本机当前有两个 Python 环境：

- **训练/GPU 演示环境 `.venv-train`**：Python 3.11、torch 2.15.0+cu132、torchvision 0.29.1+cu132、Ultralytics 8.4.254、NumPy 2.4.6、Pillow 10.0.1、Matplotlib 3.10.9、SciPy 1.17.1、opencv-contrib-python 5.1.0.95、mediapipe 0.10.35、Gradio 6.33.0；`torch.cuda.is_available()` 为 `True`（RTX 4060 Laptop）。
- **系统 Python 3.11 环境**：torch 2.15.0+cpu、torchvision 0.29.2+cpu、Ultralytics 8.4.254；可用于 CPU 推理（YOLO 服装检测速度慢于 GPU 环境）。

其他环境如果缺少 Ultralytics 或 `models/fashionpedia_yolo11s.pt`，服装检测会自动禁用并提示；主演示仍可运行 Faster R-CNN 人物/配饰分支。

## 安装

```bash
git clone https://github.com/hucool10066/homework.git
cd homework
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

如果只需要 CPU 版 PyTorch，可以先安装 CPU 版 torch / torchvision，再安装其余依赖：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`requirements.txt` 已包含全部依赖（其中 `ultralytics` 会引入 `opencv-python`）；MediaPipe 还依赖 `opencv-contrib-python`。本机实测两套 OpenCV 可以共存；如果遇到 `cv2` 导入冲突，请优先保留 `opencv-contrib-python`，再用 `pip install --no-deps ultralytics` 避免覆盖。

如果已经有按 [training/README.md](training/README.md) 创建的 `.venv-train`（CUDA + Ultralytics），也可以直接用它运行 Web 演示；`run_web_demo.bat` 会优先使用 `.venv-train`。

### 预训练权重

首次运行会自动从 PyTorch 官方地址下载并缓存：

- `fasterrcnn_resnet50_fpn_coco-258fb6c6.pth`（约 160 MB）
- `deeplabv3_resnet50_coco-cd0a2569.pth`（约 161 MB）

缓存目录为 `~/.cache/torch/hub/checkpoints`（Windows 为 `C:\Users\<用户名>\.cache\torch\hub\checkpoints`）。下载完成后即可离线运行。

Fashionpedia 微调的 YOLO11s 权重已经随仓库提供：

- `models/fashionpedia_yolo11s.pt`（约 18.3 MB）

如果该文件缺失，演示会自动禁用 YOLO 服装检测（只保留 Faster R-CNN 分支）；训练脚本和权重修复方法见 [training/README.md](training/README.md)。

MediaPipe 的 pose/face 模型已随仓库提供，无需联网下载：

- `models/pose_landmarker_lite.task`（约 5.5 MB）
- `models/blaze_face_short_range.tflite`（约 0.2 MB）

来源、许可证与隐私说明见 [models/ATTRIBUTION.md](models/ATTRIBUTION.md)。MediaPipe Tasks 可能按 Google 的隐私声明发送匿名性能/使用遥测数据（不会上传图像内容）；如果不想加载 MediaPipe，可给 CLI 加 `--no-pose`，此时自动回退到几何分界与无肤色过滤统计。

## Web 可视化界面（Gradio）

![Web 可视化界面](assets/web_demo_screenshot.png)

推荐用 Web 界面进行课堂演示：

```bash
# 本机推荐：使用已有 CUDA + Ultralytics 的环境
.\.venv-train\Scripts\python.exe app.py
# 或者激活任意已安装 requirements.txt 的环境后：
# python app.py
# 然后在浏览器打开 http://127.0.0.1:7860
```

Windows 下也可以双击项目根目录的 `run_web_demo.bat`；它会优先使用 `.venv-train`，其次 `.venv`，最后退回系统 Python。

- 首次打开页面会自动载入 01 号示例图并生成一次结果，便于确认环境正常。
- 支持上传图片、粘贴图片，或点击 5 张示例图片载入。
- 基础控制：Faster R-CNN 分数下限、YOLO11s 服装检测开关与分数下限、关键点回退时的分界比例、是否只保留 COCO 时尚类别。
- 高级参数（折叠面板）：自适应阈值比例、Faster R-CNN NMS IoU、旧配饰分数下限、是否启用自适应阈值、是否使用 MediaPipe 肩/髋关键点腰线、是否在统计主色前过滤脸部/四肢肤色、是否启用跨模型去重。
- 右侧可以切换融合结果、2×2 对比面板、检测/分割、JSON 元数据和结果文件下载。
- 结果文件保存在 `web_outputs/`（该目录已加入 `.gitignore`）。
- 第一次请求会加载 MediaPipe 模型；之后同一张图片的 Faster R-CNN/DeepLabV3 原始输出、YOLO 服装检测结果和关键点结果会缓存，调整阈值、NMS、分界比例、服装检测开关与阈值、肤色过滤时可以快速重新计算后处理与主色。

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
result["detections"]     # 检测框、类别、分数、角色
result["mask_ratio"]     # 掩码占比
result["analysis"]       # 上/下身区域主色、K、肤色剔除比例、区域来源
result["pose_used"]      # 是否使用 MediaPipe 关键点腰线
```

Jupyter 通常会自动把 Matplotlib 图显示在单元格下方；如果图形没有内嵌，先执行 `%matplotlib inline`。命令行同样可以使用：

```bash
python demo_inline.py --input examples/03_green_coat.jpg
# 只保存图片、不弹出 Matplotlib 窗口
python demo_inline.py --input examples/03_green_coat.jpg --no-show
# 观察关闭关键点后的几何回退
python demo_inline.py --input examples/03_green_coat.jpg --no-pose --no-show
```

- 默认把图保存为 `inline_figures/<图片名>_inline.png`（已加入 `.gitignore`）。
- 第一次调用会加载模型；后续调用会复用模型、原始推理与关键点缓存；`--device` 支持 `auto` / `cpu` / `cuda`。
- `show_demo()` 与 CLI 使用同一套分析代码；`--no-pose` 可关闭 MediaPipe 依赖，用于只装基础依赖的环境。

## 命令行演示

处理 `examples/` 中全部图片：

```bash
python fashion_demo.py --input examples --output results --device cpu
```

处理单张图片并改小自适应阈值比例 / NMS：

```bash
python fashion_demo.py --input examples/03_green_coat.jpg --output results \
  --device auto --adaptive-ratio 0.65 --nms-iou 0.35 --score-threshold 0.45
```

也可以当作模块运行：

```bash
python -m src.fashion_demo --input examples --output results
```

本机启用 GPU + YOLO 服装检测时，把 `python` 换成 `.\.venv-train\Scripts\python.exe`。默认会自动加载 `models/fashionpedia_yolo11s.pt`；没有 Ultralytics 或权重时会自动回退到原来的 Faster R-CNN 分支。

### 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--input` | `examples` | 单张图片或图片目录 |
| `--output` | `results` | 输出目录 |
| `--score-threshold` | `0.4` | 自适应阈值的下限；关闭自适应后作为固定阈值 |
| `--adaptive-ratio` | `0.7` | 每类阈值 = `max(ratio × 本类最高分, 下限)` |
| `--no-adaptive-score` | 关闭 | 改为固定阈值 |
| `--accessory-threshold` | `0.5` | Faster R-CNN 旧配饰类别的分数下限 |
| `--nms-iou` | `0.35` | Faster R-CNN 类内 NMS 的 IoU 阈值 |
| `--no-garment` | 关闭 | 禁用 YOLO11s 服装检测 |
| `--garment-threshold` | `0.25` | YOLO11s 服装/配饰检测的置信度阈值 |
| `--garment-iou` | `0.5` | YOLO11s 的 NMS IoU 阈值 |
| `--garment-model` | 自动 | 自定义 YOLO 权重路径（默认 `models/fashionpedia_yolo11s.pt`） |
| `--no-dedup` | 关闭 | 关闭跨模型配饰去重（默认开启，保留 YOLO 框） |
| `--dedup-iou` | `0.5` | 跨模型配饰去重的 IoU 阈值 |
| `--split-ratio` | `0.55` | 关键点回退时的人体外接框内上/下身比例 |
| `--input-short-side` | `520` | 检测/分割共享输入的短边 |
| `--input-max-side` | `1333` | 共享输入的长边上限 |
| `--max-objects` | `20` | 单图最多保留的检测框数 |
| `--device` | `auto` | `auto` / `cpu` / `cuda` |
| `--all-classes` | 关闭 | 显示全部 COCO 类别，而非只显示时尚相关类别（不影响 YOLO 服装检测） |
| `--no-pose` | 关闭 | 关闭 MediaPipe 关键点与腰线，使用几何回退 |
| `--no-skin-filter` | 关闭 | 关闭主色统计前的肤色过滤 |
| `--no-morphology` | 关闭 | 关闭掩码闭运算/填洞/开运算/最大连通域 |
| `--no-fp16` | 关闭 | 关闭 CUDA FP16 autocast（CPU 始终 FP32） |
| `--seed` | `42` | 全局随机种子与 k-means 种子 |
| `--no-panel` | 关闭 | 不生成 2×2 对比面板 |
| `--no-json` | 关闭 | 不生成 JSON 元数据 |
| `--no-gallery` | 关闭 | 不生成批量总览图 |
| `--quiet` | 关闭 | 减少终端输出 |

## 输出说明

```text
results/
├─ 01_urban_leather_result.jpg    # 检测框 + 人体掩码 + 区域与图例的融合结果
├─ 01_urban_leather_panel.jpg     # 原图 / 检测 / 分割 / 融合的 2×2 对比面板
├─ 01_urban_leather.json          # 检测框、角色、掩码处理、主色、关键点与耗时
├─ ...
└─ gallery.jpg                    # 批量运行时的总览图
```

JSON 顶层字段包括：`image_size`、`device`、`models`、`settings`、`detections`、`pose`、`segmentation`、`analysis`、`timings_seconds`、`outputs`。其中：

- `detections[*].role`：`primary`（person）/ `accessory`（旧配饰与 YOLO 配饰）/ `garment`（YOLO 服装）/ `other`；YOLO 检测框带 `source=fashionpedia_yolo11s`。
- `models`：包含两个 torchvision 模型信息，以及 `garment_detector`、`garment_weights`、`garment_classes`（YOLO 服装检测器信息）和 `cross_model_dedup` 状态。
- `settings`：还包含 `use_garment`、`garment_threshold`、`garment_iou`、`garment_max_det`、`dedup_cross_model`、`dedup_iou`。
- `segmentation.processing`：原始/清理后掩码占比、闭运算核、开运算核、连通域数量与最近邻放大标记。
- `analysis.region_source`：`pose_keypoints` 或 `geometry`；`upper_span_y` / `lower_span_y` 给出实际上下界；`shoulder_y` / `hip_y` 记录使用的像素坐标。
- `analysis.upper/lower.k`、`silhouette`、`skin_removed_ratio`：自适应 K、轮廓系数、肤色剔除比例。
- `pose.keypoints` 保存 MediaPipe 关键点像素坐标，`pose.face_boxes` 保存脸部框；默认关键点可见性/存在性阈值 0.5。
- `timings_seconds` 细分预处理、检测、分割、YOLO 服装检测、关键点、后处理、分析与缓存命中标记；设置 `--no-json` 可关闭 JSON。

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
├─ models/                         # MediaPipe 模型 + Fashionpedia 微调 YOLO11s 权重与来源说明
├─ results/                        # 已运行的示例结果（可直接查看）
├─ tools/                          # 生成流程图等辅助脚本
├─ training/                       # Fashionpedia + YOLO11 服装检测训练分支（模型已接入主演示）
└─ src/
   └─ fashion_demo/
      ├─ analyzer.py               # 高层编排、缓存、随机种子、JSON 记录
      ├─ models.py                 # 模型加载、共享 preprocessing、检测/分割原始推理与后处理
      ├─ garments.py               # 可选 YOLO11s 服装检测封装（27 类中英文映射与推理）
      ├─ analysis.py               # 掩码几何、关键点腰线、肤色过滤、自适应 K 主色
      ├─ pose.py                   # MediaPipe Pose / Face Tasks 与回退
      ├─ visualize.py              # 检测框、掩码、区域、面板、画廊
      └─ pipeline.py               # 批处理管线与 CLI
```

## 结果怎么读

![代码内直接可视化示例](assets/inline_demo_example.png)

- **检测框**：`person` 框为珊瑚色；旧 Faster R-CNN 配饰框使用各自颜色，标签以“配饰·”开头；YOLO11s 服装框为紫色、标签以“服装·”开头，YOLO 配饰框为青色、标签以“配饰·”开头。
- **图例**：会标明“人物（Faster R-CNN）”“服装检测（YOLO11s）”等来源；标签显示类别与保留分数。
- **人体掩码**：DeepLabV3 的 person 类前景区域；不是服装部件分割。
- **珊瑚色与蓝色区域**：以 MediaPipe 肩点/髋点划分的上下身估计区（关键点不可用时回退固定 55%），横线是当前腰线；头/脸部不包含在上身统计中。
- **主色统计**：k-means 对区域内的非皮肤像素聚类，输出占比最高的聚类；颜色名称由 HSV 粗分类得到。

## 已知限制

1. **检测与分割粒度不同**：YOLO11s 已提供 27 个主要服装/配饰类别的框（held-out test mAP50=0.581），但 DeepLabV3 仍只分割 `person` 掩码，不能分割上衣/裙装等服装部件；YOLO 模型也不包含 Fashionpedia 的 46 类中衣服部件、装饰和细粒度属性。
2. **上/下身仍是估计**：腰线来自肩/髋关键点，比固定 55% 更贴合人体结构，但仍不是服装部件语义分割；长款大衣、长裙会在髋线处被切成上下两段；多人物场景中当前使用单个人体姿态（`num_poses=1`）和一个腰线/肤色范围，不能按人物分别解析。
3. **肤色过滤是启发式**：使用脸部/四肢关键点限定候选范围，再用 HSV/YCrCb 阈值与脸部肤色参考筛选。光线、妆容、肤色样衣物（如米色/奶油色长裙）可能造成漏检或误删；`--no-skin-filter` 可关闭该步骤。
4. **掩码可能包含非服装区域**：`person` 掩码覆盖皮肤、头发、手、鞋以及部分随身物品和背景织物，主色统计会被这些区域影响；`--no-pose` 时统计会包含皮肤。
5. **NMS 与阈值是权衡**：IoU 0.35 可以消除 04 号图的重复人物框，但也会合并真正重叠的两个人；自适应阈值下限也需要按数据调整。
6. **定量评估范围**：训练分支已在 1000 张 held-out Fashionpedia test 上计算 mAP；5 张演示示例没有人工标注，主演示的结果分析仍以定性观察和耗时统计为主。
7. **速度与精度**：在 RTX 4060 Laptop 上 5 张示例约 1.8–2.2 秒/张（首张含初始化约 4.2 秒）；系统 Python 的 CPU 环境启用 YOLO 时约 5–6 秒/张，禁用服装检测时约 2.7–4.3 秒/张。YOLO11s 对稀有类别和小配饰的 AP 仍低于 `dress`/`pants`/`shoe` 等大类。
8. **第三方遥测**：MediaPipe Tasks 可能发送匿名性能/使用统计（不上传图像）；使用 `--no-pose` 可完全避免加载 MediaPipe 运行时。
9. **去重范围有限、未与原人物实例绑定**：跨模型去重只覆盖旧 `tie / backpack / handbag / suitcase` 与 YOLO `tie / bag_wallet` 在 IoU ≥ 0.5 时的重叠，其他语义重叠（如 `dress` 与 `skirt`）不会合并；YOLO 是整图检测，没有与某个人物框一一绑定，多人场景中的服装类别和上下身主色仍不是实例级对应关系。

## 服装检测模型训练（已训练并接入）

为了从“只能检测 person”走向真正的服装类别检测，仓库训练并接入了 [training/README.md](training/README.md) 中的 YOLO11s 服装检测器：

- **数据集**：官方 Fashionpedia。从有标注的 validation split（1158 张）中用固定种子 42 抽取 **1000 张测试集**，覆盖 27 个 main apparel 类别、4038 个 bbox；测试标注保存在 `training/manifests/`，图片放在不提交 Git 的 `datasets/`。
- **模型**：YOLO11s（COCO 预训练，Ultralytics），已在 RTX 4060 Laptop GPU 上训练 5 epochs；可通过 `--model yolo11m.pt` 选用更大模型。
- **代码**：已包含下载、YOLO 格式转换、训练、测试集评估和推理脚本；训练数据来自 Hugging Face 的 Fashionpedia train parquet（train 43,384 / val 2,396）。
- **当前状态**：模型已训练完成，权重为 `models/fashionpedia_yolo11s.pt`，已接入 `app.py` 的检测分支；验证集 best mAP50=0.611、mAP50-95=0.493，1000 张 held-out test 上 **mAP50=0.581、mAP50-95=0.468**。训练运行目录 `training/runs/fashionpedia_yolo11s/` 仍保留在本机，结果汇总见 `training/results/`。
- 官方 test 标注未公开，所以这里的“test”是官方 val 中固定留出的 1000 张带标签子集；详见训练目录说明。

## 可改进方向

- 继续训练 YOLO11s（更多 epochs）或换用 YOLO11m，提升服装类别 mAP；把服装框与人物实例绑定，并扩展跨模型去重规则（例如包类与更多配饰类别）。
- 引入服装部件分割（如 Mask R-CNN、SegFormer、SCHP 等）和 Fashionpedia 的 46 类/属性标注，从“类别框 + person 掩码”进一步走向部件级解析。
- 用多人姿态（MMPose / RTMPose）为每个检测人物分别计算腰线，并结合检测框做实例级掩码与肤色范围。
- 用更可靠的人脸/皮肤分割模型或可学习的肤色分类器替代 HSV/YCrCb 启发式，避免米色衣物被误删。
- 将 YOLO11s / Faster R-CNN 导出为 ONNX 或 TensorRT，进一步评估 GPU 推理速度并部署到无 PyTorch 的环境。
- 引入零样本检测或开放词汇模型（如 Grounding DINO / OWL-ViT），支持“红色连衣裙”“白色球鞋”等文本查询。
- 增加属性分类头（颜色、图案、材质、风格），并在现有 Gradio 界面上加入批量上传、历史记录和属性筛选。

## 项目仓库

本项目已托管在 GitHub：<https://github.com/hucool10066/homework>

项目的代码、README、依赖清单、5 张示例图片、MediaPipe 辅助模型、训练好的 YOLO11s 权重和运行结果位于仓库根目录。更新本地代码可执行：

```bash
git pull
```

## 图片与授权

- 代码采用 [MIT License](LICENSE)。
- 示例图片来自 Pexels，遵循 [Pexels License](https://www.pexels.com/license/)，摄影者与原始页面见 [examples/SOURCES.md](examples/SOURCES.md)。
- torchvision 预训练权重来自 torchvision 官方模型库，遵循其各自的开源许可。
- `models/fashionpedia_yolo11s.pt` 是在 Fashionpedia 上微调的 YOLO11s 检测器；Ultralytics YOLO11 采用 AGPL-3.0，权重仅用于本项目课程演示，商用或再分发前请确认 AGPL 条款。
- `models/` 中的 MediaPipe Pose Landmarker Lite 与 BlazeFace Short-Range 模型来自 MediaPipe Models，按 Apache License 2.0 使用；来源链接与隐私说明见 [models/ATTRIBUTION.md](models/ATTRIBUTION.md)。
- 训练分支使用的 Fashionpedia 标注/本体采用 CC BY 4.0，图片版权遵循原始 Flickr/Unsplash/Pexels 等来源条款；训练图片保存在本地 `datasets/`，不提交到仓库；1000 张测试集的 COCO 标注在 `training/manifests/`。详见 [training/README.md](training/README.md)。

## 参考

- torchvision 模型文档：<https://pytorch.org/vision/stable/models.html>
- Faster R-CNN 论文：<https://arxiv.org/abs/1506.01497>
- DeepLabV3 论文：<https://arxiv.org/abs/1706.05587>
- MediaPipe Pose Landmarker：<https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker>
- MediaPipe Face Detector：<https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector>
- MediaPipe Tasks 隐私声明：<https://ai.google.dev/edge/mediapipe/solutions/terms>
- Fashionpedia 数据集：<https://fashionpedia.github.io/home/index.html>
- Ultralytics YOLO11：<https://docs.ultralytics.com/models/yolo11/>
