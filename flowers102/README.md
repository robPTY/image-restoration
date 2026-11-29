# Flowers102 few-shot baseline

From the repository root, run:

```powershell
.venv\Scripts\python.exe flowers102\resnet_baseline.py
```

Requires PyTorch, torchvision and SciPy. The first run downloads [Flowers102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) and the [ImageNet ResNet-18 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html). The script uses the checkpoint's standard center crop and extracts one unit-length feature vector per image.

For seeds 0 through 4, it draws nested sets of 1, 2, 4 and 8 official training images per class. Each test prediction uses the nearest class mean by cosine similarity. The CSV records the fraction of test images classified correctly for each draw. The printed standard deviations describe variation across draws.
