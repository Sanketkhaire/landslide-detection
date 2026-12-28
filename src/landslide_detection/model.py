"""The first custom CNN: one landslide score for each image.

Shapes for a batch of B images:

    input       [B,   4, 256, 256]   red, green, blue and DEM
    block 1     [B,  32, 128, 128]
    block 2     [B,  64,  64,  64]
    block 3     [B, 128,  32,  32]
    block 4     [B, 256,  16,  16]
    average     [B, 256]
    linear      [B]                  one raw score (logit) per image
"""

import torch
from torch import nn

INPUT_CHANNELS = 4  # Red, green, blue and DEM.
BLOCK_CHANNELS = (32, 64, 128, 256)  # Number of filters in each block.


def make_block(channels_in: int, channels_out: int) -> nn.Sequential:
    """Create four layers that find patterns and halve the height and width."""
    return nn.Sequential(
        # Batch norm has its own shift, so a bias here would do nothing.
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
    )


class LandslideCNN(nn.Module):
    """Four blocks, an average of each final grid, and one linear layer."""

    def __init__(self):
        super().__init__()
        blocks = []
        channels_in = INPUT_CHANNELS
        for channels_out in BLOCK_CHANNELS:
            blocks.append(make_block(channels_in, channels_out))
            channels_in = channels_out  # The next block reads this block's grids.
        self.blocks = nn.Sequential(*blocks)
        self.output = nn.Linear(channels_in, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        grids = self.blocks(images)
        averages = grids.mean(dim=(2, 3))  # One number per grid.
        return self.output(averages).squeeze(1)  # [B, 1] becomes [B].
