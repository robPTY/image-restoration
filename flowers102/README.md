# Flowers102

Top-1 accuracy on 6,149 test images. Few-shot scores average five draws at 1, 2, 4 and 8 examples per class. CLIP also uses class names for zero-shot classification.

[Accuracy plot](../metrics/flowers102_shot_accuracy.png) | [MobileNetV3](mobilenet_scores.csv) | [ResNet-18](resnet18_scores.csv) | [CLIP](clip_scores.csv) | [DINOv3](dinov3_scores.csv)

Run from the repository root after [setup](../README.MD#setup).

```powershell
.venv\Scripts\python.exe flowers102\mobilenet_baseline.py
.venv\Scripts\python.exe flowers102\resnet_baseline.py
.venv\Scripts\python.exe flowers102\clip_baseline.py
.venv\Scripts\python.exe flowers102\dinov3_baseline.py
.venv\Scripts\python.exe flowers102\plot_scores.py
```
