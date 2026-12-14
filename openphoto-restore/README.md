# OpenPhoto restoration

## Setup

Run these commands from the repository root in PowerShell with a Python environment in `.venv`.

```powershell
.venv\Scripts\python.exe -m pip install -r openphoto-restore\requirements.txt
.venv\Scripts\python.exe openphoto-restore\prepare.py
```

Preparation downloads all 500 [OpenPhoto](https://huggingface.co/datasets/joshuachin/openphoto-restore-dataset) test pairs and samples 100 pairs from the first training shard (seed 42). The 10-pair subset uses the first ten. `OpenPhotoPairs` returns damaged and pristine RGB images at their original size.

## Paired restoration

A small network predicts an RGB correction at 224 x 224. It minimizes mean absolute error against the pristine photo. The pixels-only baseline uses the same network with the frozen encoder features set to zero.

```powershell
.\openphoto-restore\run_paired_benchmark.ps1
.\openphoto-restore\run_paired_benchmark.ps1 -Large
```

The first command runs 10 and 100 pairs for 200 updates each. `-Large` downloads all nine training shards and adds 1,000 and 4,500 pairs at 2,250 updates each. Both use batches of two. The larger runs change both the training set size and the number of updates.

At 100 pairs, MobileNetV3 had the highest pooled RGB PSNR (17.42 dB) and ResNet-18 had the highest mean RGB SSIM (0.8172). The damaged inputs scored 16.50 dB and 0.8082.

| Training pairs | Per-image scores | PSNR and SSIM | Example photos |
| --- | --- | --- | --- |
| 10 and 100 | [CSV](../metrics/openphoto_paired.csv) | [Plot](../metrics/openphoto_paired_scores.png) | [Comparison](../figures/openphoto_paired.png) |
| All four sizes | [CSV](../metrics/openphoto_paired_extended.csv) | [Plot](../metrics/openphoto_paired_extended_scores.png) | [Comparison](../figures/openphoto_paired_extended.png) |

## Synthetic scratches

```powershell
.\openphoto-restore\run_scratch_benchmark.ps1
```

The script draws bright and dark scratches on pristine photos and saves the exact mask for scoring. Each detector trains for 200 steps on 10 or 100 photos. OpenCV Telea fills the predicted masks. The known-mask control shows how well the same fill works with perfect localization.

The [per-image CSV](../metrics/openphoto_scratch.csv) records MSE inside scratches, MAE outside them and pixel counts for mask F1. See the [first three test photos](../figures/openphoto_scratch.png).

Both benchmark scripts reuse existing weights in `checkpoints/` and evaluate on all 500 test photos.

## Earlier baselines

- [Frozen encoders](encoder_transfer.py) fit a ridge regression to predict grayscale brightness corrections on a 7 x 7 grid. The pixel baseline uses each cell's mean and standard deviation. The encoder runs add 16 PCA features per cell. [Scores](encoder_transfer_scores.csv)
- [Frozen MAE](frozen_mae.py) reconstructs each patch from the pass in which it was hidden, using two complementary masks. Save the [ViT-B/16 checkpoint](https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_base.pth) as `checkpoints/mae_visualize_vit_base.pth`. [Scores](frozen_mae_test.csv)
- [Few-shot MAE](fewshot_mae.py) updates the decoder and mask token for 200 steps on 10 or 100 pairs. Run frozen MAE first. [Scores](fewshot_mae_test.csv)
