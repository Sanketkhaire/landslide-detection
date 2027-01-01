"""The custom CNNs: one landslide score for each image.

LandslideCNN reads all channels together, normally four. Shapes for a batch of B images:

    input       [B,   4, 256, 256]   red, green, blue and DEM
    block 1     [B,  32, 128, 128]
    block 2     [B,  64,  64,  64]
    block 3     [B, 128,  32,  32]
    block 4     [B, 256,  16,  16]
    average     [B, 256]
    linear      [B]                  one raw score (logit) per image

SeparateDemCNN reads the photo and the DEM in two paths and joins them later:

    photo       [B,   3, 256, 256]      DEM         [B,  1, 256, 256]
    3 blocks    [B, 128,  32,  32]      3 blocks    [B, 64,  32,  32]
                          joined        [B, 192, 32, 32]
                          block 4       [B, 256, 16, 16]
                          average and linear layer, as above

Each block has one or two convolutions. The shapes above are the same for both.
"""

from collections.abc import Sequence

import torch
from torch import nn

INPUT_CHANNELS = 4  # Red, green, blue and DEM.
PHOTO_CHANNELS = 3  # Red, green and blue come first.
BLOCK_CHANNELS = (32, 64, 128, 256)  # Number of filters in each block.
DEM_BLOCK_CHANNELS = (16, 32, 64)  # Half as many, because the DEM is one channel.


def make_block(channels_in: int, channels_out: int, convolutions: int = 1) -> nn.Sequential:
    """Create layers that find patterns, then halve the height and width.

    A second convolution combines the patterns that the first one found.
    """
    layers = []
    for _ in range(convolutions):
        layers += [
            # Batch norm has its own shift, so a bias here would do nothing.
            nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(),
        ]
        channels_in = channels_out  # The next convolution reads the new grids.
    return nn.Sequential(*layers, nn.MaxPool2d(kernel_size=2))


def make_path(channels_in: int, block_channels: Sequence[int], convolutions: int) -> nn.Sequential:
    """Put several blocks in a row. Each block reads the grids of the one before."""
    blocks = []
    for channels_out in block_channels:
        blocks.append(make_block(channels_in, channels_out, convolutions))
        channels_in = channels_out
    return nn.Sequential(*blocks)


class LandslideCNN(nn.Module):
    """Four blocks, an average of each final grid, and one linear layer."""

    def __init__(self, convolutions_per_block: int = 1, channels: int = INPUT_CHANNELS):
        super().__init__()
        self.blocks = make_path(channels, BLOCK_CHANNELS, convolutions_per_block)
        self.output = nn.Linear(BLOCK_CHANNELS[-1], 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        grids = self.blocks(images)
        averages = grids.mean(dim=(2, 3))  # One number per grid.
        return self.output(averages).squeeze(1)  # [B, 1] becomes [B].


class SeparateDemCNN(nn.Module):
    """Three blocks for the photo, three for the DEM, then one block for both.

    The paths join while the grids still have positions. So the last block can
    combine the color and the terrain of the same place.
    """

    def __init__(self, convolutions_per_block: int = 1):
        super().__init__()
        *photo_channels, joined_channels = BLOCK_CHANNELS
        self.photo_path = make_path(PHOTO_CHANNELS, photo_channels, convolutions_per_block)
        self.dem_path = make_path(1, DEM_BLOCK_CHANNELS, convolutions_per_block)
        self.joined_block = make_block(
            photo_channels[-1] + DEM_BLOCK_CHANNELS[-1], joined_channels, convolutions_per_block
        )
        self.output = nn.Linear(joined_channels, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # contiguous() copies the channels. The Mac GPU is much slower without it.
        photo_grids = self.photo_path(images[:, :PHOTO_CHANNELS].contiguous())
        dem_grids = self.dem_path(images[:, PHOTO_CHANNELS:].contiguous())
        # Stack the grids as extra channels; nothing is added together yet.
        grids = self.joined_block(torch.cat((photo_grids, dem_grids), dim=1))
        averages = grids.mean(dim=(2, 3))  # One number per grid.
        return self.output(averages).squeeze(1)  # [B, 1] becomes [B].
