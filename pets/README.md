# Pet breed recognition under occlusion

Download Oxford's [annotation archive](https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz) to `data/pets/annotations.tar.gz`. Run from the repository root:

```powershell
.venv\Scripts\python.exe pets\benchmark.py --masked
```

Each test image receives a gray square whose side is 45% of the image's shorter edge. The square is placed over the pet or boundary pixel closest to the foreground centroid in the central square crop. When that crop contains no foreground, placement uses the full photo. Empty trimaps use the image center. The mask is applied before each model's normal preprocessing.

The same clean support photos and class prototypes classify clean and masked inputs. The CSV reports paired breed accuracy and prediction flips across five eight-shot draws, plus CLIP with class-name prompts. The figure shows four test images with the hole outlined in red alongside their masked inputs.
