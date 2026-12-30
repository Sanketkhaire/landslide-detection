"""ConvNeXt-Tiny, a larger CNN that can start from weights learned on ImageNet.

ImageNet holds about 1.28 million everyday photos in 1,000 classes. Reusing what
a model learned there is transfer learning. Training all of its layers further
on our photos is fine-tuning.

The first use downloads about 110 MB from PyTorch and checks the file's hash.
"""

import torch
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from landslide_detection.normalization import Normalization

IMAGENET_WEIGHTS = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
# The average and spread of red, green and blue that these weights expect.
IMAGENET_AVERAGES = tuple(255 * value for value in (0.485, 0.456, 0.406))
IMAGENET_SPREADS = tuple(255 * value for value in (0.229, 0.224, 0.225))


class LandslideConvNeXt(nn.Module):
    """ConvNeXt-Tiny with a fourth input channel and one landslide score.

    With frozen=True only the last layer learns; everything else stays as it is.
    """

    def __init__(self, pretrained: bool = True, frozen: bool = False):
        super().__init__()
        network = convnext_tiny(weights=IMAGENET_WEIGHTS if pretrained else None)
        add_dem_channel(network)
        self.features = network.features  # [B, 4, 256, 256] becomes [B, 768, 8, 8].
        self.normalize, self.flatten, old_output = network.classifier
        # The old layer gives 1,000 ImageNet scores. We need one landslide score.
        self.output = nn.Linear(old_output.in_features, 1)
        self.frozen = frozen
        if frozen:
            self.features.requires_grad_(False)
            self.normalize.requires_grad_(False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        averages = self.features(images).mean(dim=(2, 3), keepdim=True)
        return self.output(self.flatten(self.normalize(averages))).squeeze(1)

    def train(self, mode: bool = True) -> "LandslideConvNeXt":
        """Switch to training mode. Frozen layers stay in evaluation mode.

        In training mode ConvNeXt skips some layers at random, which only adds
        noise when those layers cannot learn.
        """
        super().train(mode)
        if self.frozen:
            self.features.eval()
        return self


def add_dem_channel(network: nn.Module) -> None:
    """Let the first layer read four channels instead of three.

    The new DEM weights start at zero, so the model first ignores the DEM and
    behaves exactly like the original. Training can then change them.
    """
    old = network.features[0][0]
    new = nn.Conv2d(4, old.out_channels, old.kernel_size, old.stride)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :3] = old.weight
        new.bias.copy_(old.bias)
    network.features[0][0] = new


def use_imagenet_colors(measured: Normalization) -> Normalization:
    """Use the ImageNet numbers for the photo and keep the measured DEM numbers."""
    return Normalization(
        IMAGENET_AVERAGES + measured.averages[3:], IMAGENET_SPREADS + measured.spreads[3:]
    )
