# Oxford-IIIT Pets

[Breed accuracy by training set size](../metrics/pets_shot_accuracy.png) uses the [clean test scores](scores.csv). To regenerate the scores and plot from the repository root, run

```powershell
.venv\Scripts\python.exe pets\benchmark.py
.venv\Scripts\python.exe flowers102\plot_scores.py --dataset pets
```

## Occlusion test

Download the [annotations](https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz) to `data/pets/annotations.tar.gz`, then run

```powershell
.venv\Scripts\python.exe pets\benchmark.py --masked
```

A gray square covers part of each pet before preprocessing. Its side measures 45% of the shorter image edge. The trimap places the square near the center of the pet. [Examples](../figures/pets_foreground_masks.png)

The [paired scores](masked_scores.csv) track breed accuracy and prediction changes on the same photos with and without the square. Each model uses five draws of eight clean examples per breed. CLIP also runs with class names alone.
