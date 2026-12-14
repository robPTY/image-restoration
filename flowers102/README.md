# Flowers102 few-shot classification

CLIP classified 66.43% of the test images correctly using class names alone. One labeled example per class gave 61.60%, and two gave 76.21%.

| Images per class | MobileNetV3 top-1 | ResNet-18 top-1 | CLIP top-1 |
|---:|---:|---:|---:|
| 0 | N/A | N/A | 66.43% |
| 1 | 39.88% | 40.79% | 61.60% |
| 2 | 51.83% | 55.36% | 76.21% |
| 4 | 63.47% | 67.21% | 85.09% |
| 8 | 70.13% | 73.97% | 89.32% |

Per-draw scores are in [mobilenet_scores.csv](mobilenet_scores.csv), [resnet18_scores.csv](resnet18_scores.csv) and [clip_scores.csv](clip_scores.csv).

[Accuracy plot](../metrics/flowers102_shot_accuracy.png)

## Reproduce the results

From the repository root, run the following in PowerShell with PyTorch, torchvision, SciPy, timm, Matplotlib and `open_clip_torch==2.32.0` installed.

```powershell
.venv\Scripts\python.exe flowers102\mobilenet_baseline.py
.venv\Scripts\python.exe flowers102\resnet_baseline.py
.venv\Scripts\python.exe flowers102\clip_baseline.py
.venv\Scripts\python.exe flowers102\plot_scores.py
```

The scripts download [Flowers102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) and pretrained weights. Each model assigns the 6,149 test images to the nearest class mean by cosine similarity. The table averages five nested draws of training images (seeds 0 through 4). Zero-shot CLIP uses the prompt `a photo of a {name}, a type of flower.`
