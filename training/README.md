# 服装检测模型训练（Fashionpedia + YOLO11）

这一目录是 2026-12-23 新增的服装检测训练分支，用来解决主演示系统只能检测 `person` / 少量配饰、不能输出上衣/裙子/鞋包类别的问题。已经用 **YOLO11** 训练出第一版服装检测器（5 epochs，held-out test mAP50=0.581），并复制到 `models/fashionpedia_yolo11s.pt` 接入主演示的 `app.py` / `pipeline.py`。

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
- **当前状态（2026-12-23）**：已经使用 GPU 完成第一版训练：train 43,384 / val 2,396 / test 1,000，YOLO11s 训练 5 epochs（约 48 分钟）；验证集最佳 mAP50=0.611、mAP50-95=0.493；1000 张 held-out test 上 mAP50=0.581、mAP50-95=0.468。结果表和逐类指标在 `training/results/`，权重为 `models/fashionpedia_yolo11s.pt`（训练运行目录 `training/runs/fashionpedia_yolo11s/` 仍保留在本机）。

## 为什么选择这个数据集和模型

Fashionpedia 的标注覆盖上衣、裙子、裤装、鞋、包、眼镜、帽子等真实服装类别，而且官方 train/val 有公开标注，适合从 COCO 预训练模型迁移。YOLO11s 是单阶段检测模型，训练/推理接口简单，能在 8 GB 显存的 RTX 4060 Laptop 上运行；该模型使用 COCO 80 类预训练权重，训练时会把 80 类输出头替换为 Fashionpedia 的 27 类。

> 许可提示：Fashionpedia 的标注/本体采用 CC BY 4.0；图片版权归原来的 Flickr/Unsplash/Pexels 等来源，使用时需要遵守相应条款。Ultralytics 采用 AGPL-3.0，课程/研究项目使用没有问题；如果以后闭源商用，需要确认许可证或换用其他检测器。

## 数据集目录

```text
fashion-vision-demo/
├─ training/
│  ├─ prepare_fashionpedia.py     # 官方 S3 下载、切分、转 YOLO
│  ├─ import_hf_train.py          # 从 HF parquet 导入训练集
│  ├─ train_yolo.py               # 训练
│  ├─ evaluate_yolo.py            # 在 1000 张测试集上评估
│  ├─ predict_yolo.py             # 推理并输出标注图/JSON
│  ├─ requirements-train.txt
│  ├─ results/                    # 本次训练/测试指标与配置快照
│  └─ manifests/                  # 已提交的 1000 张测试标注
└─ datasets/                      # 不提交 Git，保存在本机
   ├─ fashionpedia/
   │  ├─ annotations/             # 官方 COCO JSON
   │  ├─ archives/                # 官方图片 zip
   │  └─ hf_train/                # 7 个 HF train parquet 分片（备选来源）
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

最后的 `python -c` 命令应该输出 `True`。当前系统 Python 里的 `torch 2.15.0+cpu` 是 CPU 版，不适合训练；它不影响本机已有的演示系统。本机 `.venv-train` 实际已安装 `torch 2.15.0+cu132`、`torchvision 0.29.1+cu132`、Ultralytics 8.4.254 和 pyarrow 27.0.0，`torch.cuda.is_available()` 为 `True`。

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
- val：如果 train 文件已下载，使用剩下的 158 张官方 val 图片 + train 中 5% 的图片（seed=43；HF 导入脚本用按 image_id 的确定性抽样）；否则暂时只有 158 张；
- train：官方 train 中剩余的约 95% 图片（约 4.3 万张）；
- 27 个类别全部出现在 1000 张测试集中。

如果只想重新生成测试集，不需要下载 train，直接运行 `build` 即可（会警告 train split 为空）。

### 备选：从 Hugging Face parquet 导入 train（本次实际使用）

本机访问 S3 时速度不稳定，因此本次训练使用 Hugging Face 的 `detection-datasets/fashionpedia` 导出。它包含 7 个 train parquet 分片（约 3.2 GB），图片字节和 bbox 都嵌在文件中。把分片放到 `datasets/fashionpedia/hf_train/`（文件名 `train-00000-of-00007.parquet` 到 `train-00006-of-00007.parquet`），然后运行：

```powershell
python -m pip install pyarrow
python training\import_hf_train.py
```

`import_hf_train.py` 会保留已有的 1000 张 test 和 158 张官方 val，读取 7 个 train 分片（共 45,623 张图），过滤出至少含一个 main 类别的图片，用确定性抽样把约 5% 分到 val，其余写入 train，并跳过与官方 val/test 重叠的 image_id。

本机实际生成的数据为：**train 43,384 / val 2,396 / test 1,000**；train 有 155,232 个 bbox。分片可以在 Hugging Face 数据集页的 Data Files 中下载；本机是通过 `hf-mirror.com` 下载的。

> 注意：HF parquet 的 bbox 字段是 `[x_min, y_min, x_max, y_max]`，而官方 COCO JSON 是 `[x, y, width, height]`；`import_hf_train.py` 已经做了转换。直接用 HF bbox 训练会让 HF val 看起来正常，但官方 val/test 上检测框会整体错位。

## 3. 训练

预训练权重默认使用 `yolo11s.pt`。训练脚本会优先使用 `training/weights/` 或项目根目录下的本地权重；若找不到，会尝试从 `hf-mirror.com` / Hugging Face 的 `Ultralytics/YOLO11` 下载，避免 GitHub Release 被网络阻断时无法训练。本机已提前下载 `yolo11s.pt` 和 `yolo11n.pt`。

```powershell
python training\train_yolo.py --model yolo11s.pt --epochs 5 --imgsz 640 --batch 16 --device 0 --workers 4
```

- 默认读取 `datasets/fashionpedia_yolo/fashionpedia.yaml`。
- 本次实际通过以上命令训练 5 轮（约 48 分钟），得到 test mAP50=0.581；想要更高精度可以把 `--epochs` 增加到 10–20，或换成 `--model yolo11m.pt`，但训练时间/显存占用会明显增加。
- 如果显存不足，把 `--batch` 降到 8 或 4。
- 想先快速验证代码，可以加 `--fraction 0.05 --epochs 3`（只训练约 5% 图片）。
- 训练结果默认在 `training/runs/fashionpedia_yolo11s/`，最佳权重为 `weights/best.pt`。

### 本次实际结果（2026-12-23）

| split | images | precision | recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| val（best epoch=5） | 2,396 | 0.675 | 0.585 | 0.611 | 0.493 |
| test（官方 val 留出集） | 1,000 | 0.633 | 0.565 | **0.581** | **0.468** |

完整结果和逐类指标保存在 [training/results/README.md](results/README.md)。测试集上检测效果较好的类别包括 `dress`、`pants`、`shoe`、`glasses`、`hat`；样本极少的类别（如 `cape`、`leg_warmer`、`tie`）AP 波动较大。

## 4. 在 1000 张测试集上评估

```powershell
python training\evaluate_yolo.py --weights training\runs\fashionpedia_yolo11s\weights\best.pt --split test
```

脚本会调用 Ultralytics 的 `model.val(split="test")`，并在运行目录写入 `eval_summary.json`。关键指标包括 mAP50、mAP50-95、precision、recall 等；同时会生成混淆矩阵、PR 曲线等 Ultralytics 图表。

## 5. 推理

```powershell
python training\predict_yolo.py --weights training\runs\fashionpedia_yolo11s\weights\best.pt --source examples --conf 0.25 --save-json training\runs\predict\examples.json
```

推理结果图片和 JSON 会写到 `training/runs/predict/predict/`。该模型已经接入主演示：`app.py` 的“YOLO11s 服装检测”开关和 `pipeline.py` 默认都会加载 `models/fashionpedia_yolo11s.pt`。

## 6. 后续可继续做的事

1. 继续训练更多轮次（本次 5 epochs）或改用 YOLO11m，以获得更高 mAP。
2. 跨模型配饰去重已实现（旧 `tie/backpack/handbag/suitcase` 与 YOLO `tie/bag_wallet` 重叠时保留 YOLO 框）；仍可扩展去重规则，并把服装框与人物实例绑定。
3. 权重已经复制到 `models/fashionpedia_yolo11s.pt` 并接入主演示；训练数据、`.venv-train` 和 `training/runs/` 仍保留在本机，不提交 Git。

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
