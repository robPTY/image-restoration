# OpenPhoto Restore

From the repository root, use the project environment to prepare the [paired photos](https://huggingface.co/datasets/joshuachin/openphoto-restore-dataset).

```powershell
.venv\Scripts\python.exe -m pip install -r openphoto-restore\requirements.txt
.venv\Scripts\python.exe openphoto-restore\prepare.py
```

The loader returns damaged and pristine RGB PIL images at their original dimensions. Pass a paired transform for aligned crops, resizing and tensor conversion. In a script in this directory:

```python
from dataloaders import OpenPhotoPairs

test = OpenPhotoPairs("test")
support = OpenPhotoPairs("train", shots=10)
damaged, pristine = test[0]
```

The test set contains all 500 official pairs. For local storage, preparation samples 100 pairs from the first official training shard with seed 42. The 10-shot set is the first ten of those 100. Both manifests record source row indices.

## Frozen encoder transfer

For the separate three-encoder brightness restoration benchmark, run `.venv\Scripts\python.exe openphoto-restore\encoder_transfer.py` from the repository root. Each frozen encoder contributes a 7 × 7 feature grid. PCA on the support images retains 16 components per cell. A ridge regression with penalty 0.01 on the mean squared error scale predicts the clean-minus-damaged grayscale brightness from those components and the cell's pixel mean and standard deviation. The pixel-only control uses the same regression with just the two pixel statistics. The script upsamples the correction, adds it to the damaged image, and writes per-image scores to `encoder_transfer_scores.csv`. The 10- and 100-pair fits share the MAE test split and metrics.

## Frozen MAE

Place Meta's [ViT-B/16 pixel-reconstruction checkpoint](https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_base.pth) in `checkpoints/mae_visualize_vit_base.pth`. Run from the repository root:

```powershell
.venv\Scripts\python.exe openphoto-restore\frozen_mae.py
```

Each test photo is resized to 224 × 224 with bicubic interpolation. Two complementary random masks hide half the patches each (seed 42 + test index). Each output patch comes from the pass in which it was hidden. The script saves per-image grayscale PSNR and SSIM for both the input and reconstruction in `frozen_mae_test.csv` and plots the first three test pairs in `figures/openphoto_frozen_mae.png`.

## Few-shot MAE

After the frozen evaluation, reproduce both independent fine-tunes and their test scores with:

```powershell
.venv\Scripts\python.exe openphoto-restore\fewshot_mae.py
```

Both runs start from the original checkpoint and update the decoder and mask token using normalized RGB pixel MSE against the clean target. Each takes 200 single-image AdamW steps (learning rate 0.00001, weight decay 0.01), shuffling the support images each epoch and drawing new masks each step. The 10-pair run sees each pair 20 times and the 100-pair run sees each pair twice. The script saves decoder weights in `checkpoints/`, all four methods' per-image scores in `fewshot_mae_test.csv`, and a comparison of the first three test photos in `figures/openphoto_fewshot_mae.png`.
