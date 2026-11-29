# Flowers102 few-shot baseline

From the repository root, run:

```powershell
.venv\Scripts\python.exe flowers102\resnet_baseline.py
```

Requires PyTorch, torchvision and SciPy. The first run downloads [Flowers102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) and the [ImageNet ResNet-18 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html). The script uses the checkpoint's standard center crop and extracts one unit-length feature vector per image.

For seeds 0 through 4, it draws nested sets of 1, 2, 4 and 8 official training images per class. Each test prediction uses the nearest class mean by cosine similarity. The CSV records the fraction of test images classified correctly for each draw. The printed standard deviations describe variation across draws.

## Frozen CLIP comparison

Run `.venv\Scripts\python.exe -m pip install open_clip_torch==2.32.0` and then `.venv\Scripts\python.exe flowers102\clip_baseline.py`. This evaluates OpenAI ViT-B/32 with its checkpoint preprocessing. Zero-shot uses the prompt “a photo of a {name}, a type of flower.” Few-shot uses image prototypes and the same five support draws as ResNet. Both use the 6,149 official test images.

Run `.venv\Scripts\python.exe flowers102\mobilenet_baseline.py` for MobileNetV3-Small 0.5× (requires timm). It pools the last convolutional block into 288 features, using 272,288 pretrained parameters. With zero labeled images, the two image-only CNNs have no mapping from their features to all 102 flower names.

| Images per class | MobileNetV3 top-1 | ResNet-18 top-1 | CLIP top-1 |
|---:|---:|---:|---:|
| 0 | N/A | N/A | 66.43% |
| 1 | 39.88% | 40.79% | 61.60% |
| 2 | 51.83% | 55.36% | 76.21% |
| 4 | 63.47% | 67.21% | 85.09% |
| 8 | 70.13% | 73.97% | 89.32% |

Per-draw scores are in [mobilenet_scores.csv](mobilenet_scores.csv), [resnet18_scores.csv](resnet18_scores.csv) and [clip_scores.csv](clip_scores.csv).
