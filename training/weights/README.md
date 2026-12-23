# 预训练权重目录

这个目录用来放 Ultralytics 的 COCO 预训练权重，`.pt` 文件由 `.gitignore` 排除，不提交到 GitHub。

- 默认模型：`yolo11s.pt`（已在本机下载）。
- 训练脚本 `train_yolo.py` 会先查这里和项目根目录的本地权重；如果找不到，会自动尝试：
  1. `https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/<name>`
  2. `https://huggingface.co/Ultralytics/YOLO11/resolve/main/<name>`
- 也可以手动下载：

```powershell
curl.exe -L -o training\weights\yolo11s.pt https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/yolo11s.pt
```

模型采用 AGPL-3.0 许可；课程/研究使用请保留来源说明。
