# Fashionpedia → YOLO11s 训练结果

训练日期：2026-12-23。训练在 RTX 4060 Laptop GPU (8 GB) 上完成，模型从 COCO 预训练的 YOLO11s 开始，在 27 个 Fashionpedia main apparel 类别上微调。

## 数据与配置

| 项目 | 值 |
| --- | --- |
| train / val / test | 43,384 / 2,396 / 1,000 张 |
| 类别数 | 27 |
| 输入尺寸 / batch | 640 / 16 |
| 训练轮数 | 5 |
| 数据来源 | HF `detection-datasets/fashionpedia` parquet（train）+ 官方 val 标注（test） |
| 验证集 | 剩余 158 张官方 val + 5% HF train |
| 测试集 | 从官方 val 固定留出的 1000 张（seed=42） |

## 指标

| split | images | precision | recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| val（best epoch=5） | 2,396 | 0.675 | 0.585 | 0.611 | 0.493 |
| test（官方 val 留出集） | 1,000 | 0.633 | 0.565 | **0.581** | **0.468** |

- 训练耗时（results.csv 累计 `time`）：约 2,868 秒，约 47.8 分钟。
- 测试集上的强项包括 `dress`、`pants`、`shoe`、`glasses`、`hat`；很少出现的类（如 `cape`、`leg_warmer`、`tie`、`umbrella`）样本极少，AP 波动大。
- 27 类逐类指标见 `fashionpedia_yolo11s_test_metrics.json`（含 `per_class`）。

## 权重与复现

- 本次最佳模型在本机：`training/runs/fashionpedia_yolo11s/weights/best.pt`（约 18.3 MB）。
- 权重 SHA-256：`226B3BBA4566FCFA1B04AFC6CB10BF3C1DE2990FE6B660CF16F2B624F19E8477`。
- 训练日志/图表和权重位于 `training/runs/`，该目录不提交 Git（`.pt` 也不入库）。
- 训练命令：

```powershell
python training\train_yolo.py --model yolo11s.pt --epochs 5 --imgsz 640 --batch 16 --device 0 --workers 4
```

- 测试命令：

```powershell
python training\evaluate_yolo.py --weights training\runs\fashionpedia_yolo11s\weights\best.pt --split test
```

## 注意

- 官方 Fashionpedia test 标注不公开；这里的 1000 张测试图来自官方 val，是固定留出的带标签子集。
- HF parquet 的 bbox 为 `[x_min, y_min, x_max, y_max]`，官方 COCO JSON 为 `[x, y, width, height]`；`import_hf_train.py` 已做转换，并会清理 Ultralytics 标签缓存。旧缓存曾导致重新生成标签后仍使用旧框，训练后请在官方测试标注上重新验证。
