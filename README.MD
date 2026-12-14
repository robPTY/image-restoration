# Image restoration

Does a frozen image encoder help restore damaged photos? On the 500 OpenPhoto test pairs, the pixels-only model reached the highest pooled RGB PSNR (18.30 dB with 1,000 training pairs) and the highest mean SSIM (0.8227 with 4,500 pairs).

![OpenPhoto PSNR and SSIM by training set size](metrics/openphoto_paired_extended_scores.png)

[OpenPhoto](openphoto-restore/README.md) covers paired restoration, synthetic scratches and MAE reconstruction. [Flowers102](flowers102/README.md) and [Oxford-IIIT Pets](pets/README.md) test the same three encoders on recognition.

[Metrics](metrics/) contains the score plots and per-image benchmark results. [Figures](figures/) contains image comparisons.
