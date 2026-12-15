# OpenPhoto Restore

Run from the repository root after [setup](../README.MD#setup). The first command downloads 100 training pairs and all 500 test pairs from [OpenPhoto](https://huggingface.co/datasets/joshuachin/openphoto-restore-dataset).

```powershell
.venv\Scripts\python.exe openphoto-restore\prepare.py
.\openphoto-restore\run_paired_benchmark.ps1
```

The benchmark trains the same RGB restoration head with pixels alone or with frozen MobileNetV3, ResNet-18 or CLIP features. Existing checkpoints are reused.

| Training pairs | Updates per model | Command |
| --- | ---: | --- |
| 10 and 100 | 200 | `run_paired_benchmark.ps1` |
| Add 1,000 and 4,500 | 2,250 | `.\openphoto-restore\run_paired_benchmark.ps1 -Large` |

## DINOv3

For local training, run the following after preparing the data.

```powershell
.venv\Scripts\python.exe openphoto-restore\paired_transfer.py train --model dinov3 --shots 100 --output checkpoints/paired-dinov3-100.pt
.venv\Scripts\python.exe openphoto-restore\paired_transfer.py evaluate --checkpoints checkpoints/paired-dinov3-100.pt --output metrics/paired-dinov3-100.csv
```

To reproduce all four DINOv3 runs on an L4, install and authenticate Modal first. Add `--download-only` to either Modal command to fetch existing results.

```powershell
.venv\Scripts\python.exe -m modal run openphoto-restore/modal_paired.py
.venv\Scripts\python.exe -m modal run openphoto-restore/modal_paired.py --large
.venv\Scripts\python.exe openphoto-restore/plot_paired_scores.py --dinov3 --extended
```

[PSNR and SSIM](../metrics/openphoto_paired_extended_dinov3_scores.png) | [Baseline scores](../metrics/openphoto_paired_extended.csv) | [DINOv3 small runs](../metrics/paired-dinov3.csv) | [DINOv3 large runs](../metrics/paired-dinov3-large.csv)

## Other experiments

- [Scratch repair](../figures/openphoto_scratch.png) - run `.\openphoto-restore\run_scratch_benchmark.ps1` after preparing OpenPhoto.
- [Cross-dataset transfer](cross_dataset.py) - use `--shots 1000` with local pixels-only and DINOv3 checkpoints for DeRaindrop, DIV2K and VisA.
- [Image retrieval](dinov3_retrieval.py) - match damaged photos to pristine originals.
- [Grayscale regression](encoder_transfer.py) - compare local intensity statistics with frozen features.
- [Masked autoencoder](frozen_mae.py) - save the [weights](https://dl.fbaipublicfiles.com/mae/visualize/mae_visualize_vit_base.pth) as `checkpoints/mae_visualize_vit_base.pth`. Run `frozen_mae.py` before `fewshot_mae.py`.
