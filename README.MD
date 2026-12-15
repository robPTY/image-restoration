# Image restoration

We compared four frozen encoders with a pixels-only baseline on 500 OpenPhoto test pairs. DINOv3 had the highest pooled RGB PSNR (18.65 dB with 1,000 training pairs). Pixels alone had the highest mean SSIM (0.8227 with 4,500 pairs).

## Setup

Run from the repository root in PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Experiments

- [OpenPhoto Restore](openphoto-restore/README.md) - paired restoration and scratch repair
- [Flowers102](flowers102/README.md) - flower classification
- [Oxford-IIIT Pet](pets/README.md) - breed classification and occlusion tests

[Restoration scores](metrics/openphoto_paired_extended_dinov3_scores.png) - [Image comparisons](figures/) - [Project proposal](Group9_CISC_6000_Proposal.pdf)
