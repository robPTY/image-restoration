import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.layers(x)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_conv = nn.Conv2d(3, 48, 3, padding=1)
        self.blocks = nn.Sequential(*(ResidualBlock(48) for _ in range(8)))
        self.output_conv = nn.Conv2d(48, 12, 3, padding=1)
        self.upsample = nn.PixelShuffle(2)

    def forward(self, lr):
        features = self.blocks(self.input_conv(lr))
        residual = self.upsample(self.output_conv(features))
        base = F.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False)
        return base + residual
