# Oxford-IIIT Pet

Breed accuracy across 37 classes. Each model uses the same five draws at 1, 2, 4 and 8 examples per breed. Zero-shot CLIP uses breed and species names.

[Accuracy plot](../metrics/pets_shot_accuracy.png) | [Baselines](scores.csv) | [DINOv3](dinov3_scores.csv)

Run from the repository root after [setup](../README.MD#setup).

```powershell
.venv\Scripts\python.exe pets\benchmark.py
.venv\Scripts\python.exe pets\benchmark.py --dinov3
.venv\Scripts\python.exe flowers102\plot_scores.py --dataset pets
```

## Occlusion test

Save the [annotations](https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz) to `data/pets/annotations.tar.gz`. The test covers part of each animal with a gray square and compares breed predictions before and after masking.

```powershell
.venv\Scripts\python.exe pets\benchmark.py --masked
.venv\Scripts\python.exe pets\benchmark.py --masked --dinov3
```

[Examples](../figures/pets_foreground_masks.png) | [Baselines](masked_scores.csv) | [DINOv3](dinov3_masked_scores.csv)
