# 服装检测模型训练（Fashionpedia + YOLO11）

这一目录是 2026-12-23 新增的服装检测训练分支，用来解决主演示系统只能检测 `person` / 少量配饰、不能输出上衣/裙子/鞋包类别的问题。主演示仍然使用原来的 torchvision + MediaPipe 管线，本目录单独训练一个 **YOLO11 服装检测器**，训练完成后可以再接入 `app.py`。

## 已完成的准备

- **数据集**：使用官方 [Fashionpedia](https://fashionpedia.github.io/home/index.html)（[GitHub](https://github.com/cvdfoundation/fashionpedia)）。
- **1000 张带标签的测试集**：从官方 validation split 的 1158 张有标注图片中，用固定随机种子 `42` 取 1000 张；覆盖全部 27 个 main apparel 类别，共 4038 个 bbox。
- **为什么不是官方 test**：Fashionpedia 官方 test 图像没有公开标注；所以这里把官方 val 分成 1000 张 test 和 158 张 validation，并把 test 标注单独保存在 `training/manifests/`。
- **类别**：默认使用 27 个主服装/配饰类别（Fashionpedia category ID 0–26）；衣服部件、装饰等 19 个小类默认不训练。可用 `--class-mode all` 改为 46 类。
- **模型**：默认 **YOLO11s**（COCO 预训练权重），兼顾精度、显存和训练时间；若 8 GB 显存和时间允许，可在训练时改为 `--model yolo11m.pt`。
- **测试集图片**：已经在本机 `datasets/fashionpedia_yolo/images/test/` 下准备好 1000 张图片和 YOLO 标注；图片体积较大且受原始来源许可约束，不提交进 Git。
- **测试集标注文件**：已提交到 `training/manifests/`：
  - `fashionpedia_main27_test1000.txt`：1000 张测试图的文件名清单；
  - `fashionpedia_main27_test1000_coco.json`：这 1000 张图片的 COCO 格式标注（含 4038 个目标框）；
  - `fashionpedia_main27_classes.json`：27 类映射。
- **当前状态**：测试集已构建完成；本机 `.venv-train` 已安装 Ultralytics（当前使用 CPU 版 torch），并用 24 张训练图 + 8 张验证图跑通了 1 epoch 冒烟测试。官方 train 文件（约 3.3 GB 图片 + 542 MB 标注）尚未下载，CUDA 版 torch 尚未安装，因此完整训练还没有开始。

## 为什么选择这个数据集和模型

Fashionpedia 的标注覆盖上衣、裙子、裤装、鞋、包、眼镜、帽子等真实服装类别，而且官方 train/val 有公开标注，适合从 COCO 预训练模型迁移。YOLO11s 是单阶段检测模型，训练/推理接口简单，能在 8 GB 显存的 RTX 4060 Laptop 上运行；该模型使用 COCO 80 类预训练权重，训练时会把 80 类输出头替换为 Fashionpedia 的 27 类。

> 许可提示：Fashionpedia 的标注/本体采用 CC BY 4.0；图片版权归原来的 Flickr/Unsplash/Pexels 等来源，使用时需要遵守相应条款。Ultralytics 采用 AGPL-3.0，课程/研究项目使用没有问题；如果以后闭源商用，需要确认许可证或换用其他检测器。

## 数据集目录

```text
fashion-vision-demo/
├─ training/
│  ├─ prepare_fashionpedia.py     # 下载、切分、转 YOLO
│  ├─ train_yolo.py               # 训练
│  ├─ evaluate_yolo.py            # 在 1000 张测试集上评估
│  ├─ predict_yolo.py             # 推理并输出标注图/JSON
│  ├─ requirements-train.txt
│  └─ manifests/                  # 已提交的 1000 张测试标注
└─ datasets/                      # 不提交 Git，保存在本机
   ├─ fashionpedia/
   │  ├─ annotations/             # 官方 COCO JSON
   │  └─ archives/                # 官方图片 zip
   └─ fashionpedia_yolo/
      ├─ images/train|val|test
      ├─ labels/train|val|test
      ├─ fashionpedia.yaml        # Ultralytics 数据配置
      ├─ classes.json
      ├─ dataset_stats.json
      ├─ test1000_coco.json
      └─ test1000.txt
```

## 1. 创建独立训练环境

建议使用独立虚拟环境，避免 Ultralytics 依赖的 OpenCV 与主演示环境的 OpenCV 冲突。本机已经创建了 `.venv-train`；如果从 GitHub 重新克隆，按下面命令重建。

```powershell
cd "F:\Tencent Files\时尚智能课程作业\fashion-vision-demo"
py -3.11 -m venv .venv-train
.\.venv-train\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 在 PyTorch 官网按本机 CUDA 驱动选择 CUDA 版 torch / torchvision；
# 本机驱动支持 CUDA 13.4，cu132 wheel index 可以使用（以官网最新说明为准）。
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r training\requirements-train.txt

python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

最后的 `python -c` 命令应该输出 `True`。当前系统 Python 里的 `torch 2.15.0+cpu` 是 CPU 版，不适合训练；它不影响本机已有的演示系统。

## 2. 数据准备

当前本机已经有的文件：

```text
datasets/fashionpedia/annotations/instances_attributes_val2020.json
datasets/fashionpedia/archives/val_test2020.zip
```

这两个文件用于已生成的 1000 张测试集。需要训练时，再下载官方 train 部分：

```powershell
# 训练标注约 542 MB，训练图片约 3.34 GB
python training\prepare_fashionpedia.py download --split train

# 重新构建：生成 train / val / test 三个 YOLO split
python training\prepare_fashionpedia.py build
```

`build` 的规则：

- test：`seed=42` 从官方 val 的 1158 张有标注图片中抽取 1000 张；
- val：如果 train 文件已下载，使用剩下的 158 张官方 val 图片 + 官方 train 中 5% 的图片（seed=42+1）；否则暂时只有 158 张；
- train：官方 train 中剩余的约 95% 图片（约 4.3 万张）；
- 27 个类别全部出现在 1000 张测试集中。

如果只想重新生成测试集，不需要下载 train，直接运行 `build` 即可（会警告 train split 为空）。

## 3. 训练

预训练权重默认使用 `yolo11s.pt`。训练脚本会优先使用 `training/weights/` 或项目根目录下的本地权重；若找不到，会尝试从 `hf-mirror.com` / Hugging Face 的 `Ultralytics/YOLO11` 下载，避免 GitHub Release 被网络阻断时无法训练。本机已提前下载 `yolo11s.pt` 和 `yolo11n.pt`。

```powershell
python training\train_yolo.py --model yolo11s.pt --epochs 80 --imgsz 640 --batch 8 --device 0
```

- 默认读取 `datasets/fashionpedia_yolo/fashionpedia.yaml`。
- 如果显存不足，把 `--batch` 降到 4。
- 想先快速验证代码，可以加 `--fraction 0.05 --epochs 3`（只训练约 5% 图片）。
- 训练结果默认在 `training/runs/fashionpedia_yolo11s/`，最佳权重为 `weights/best.pt`。
- 想要更高精度可以换成 `--model yolo11m.pt`，但训练时间/显存占用会明显增加。

## 4. 在 1000 张测试集上评估

```powershell
python training\evaluate_yolo.py --weights training\runs\fashionpedia_yolo11s\weights\best.pt --split test
```

脚本会调用 Ultralytics 的 `model.val(split="test")`，并在运行目录写入 `eval_summary.json`。关键指标包括 mAP50、mAP50-95、precision、recall 等；同时会生成混淆矩阵、PR 曲线等 Ultralytics 图表。

## 5. 推理

```powershell
python training\predict_yolo.py --weights training\runs\fashionpedia_yolo11s\weights\best.pt --source examples --conf 0.25 --save-json training\runs\predict\examples.json
```

推理结果图片和 JSON 会写到 `training/runs/predict/predict/`；后续可以把该模型接入 `app.py` 的检测分支。

## 6. 当前仍未完成的事

1. 在本机 `.venv-train` 中安装 CUDA 版 torch / torchvision，使 `torch.cuda.is_available()` 为 `True`（当前能用的是 CPU 版 torch）。
2. 下载官方 train 图片和标注（约 3.9 GB），然后重新运行 `build`。
3. 运行训练并查看 test 集 mAP（目前只做过 1 epoch 的小样本冒烟测试）。
4. 训练完成后，把 YOLO 模型接入主演示系统的检测分支；目前 `app.py` 仍使用原来的 Faster R-CNN。

## 测试集标注说明

- `training/manifests/fashionpedia_main27_test1000_coco.json` 有 1000 张图片、4038 个框，类别为 27 个 main apparel 类别，图像级来源字段仍保留在 COCO `images` / `licenses` 中。
- 这份测试集不是官方 test（官方 test 标注不公开），而是从官方 val 中固定留出的带标注子集。用于课程内比较时可以明确写成“Fashionpedia val 1000-image hold-out”。
- 如果要复现图片：官方 `val_test2020.zip` 中的 1158 张 val 图都可以在 `datasets/fashionpedia/archives/val_test2020.zip` 的 `test/` 目录下找到（官方打包时的目录名如此），脚本会按文件名匹配。

## 参考

- Fashionpedia: <https://fashionpedia.github.io/home/index.html>
- Fashionpedia GitHub: <https://github.com/cvdfoundation/fashionpedia>
- Fashionpedia 论文: Jia et al., ECCV 2020, <https://arxiv.org/abs/2004.12276>
- Ultralytics YOLO11: <https://docs.ultralytics.com/models/yolo11/>
- PyTorch 安装工具: <https://pytorch.org/get-started/locally/>
