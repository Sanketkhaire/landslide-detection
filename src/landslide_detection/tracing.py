"""ConvNeXt-Tiny with a tracing head: during training it must also show WHERE the landslide is.

    photo      [B,   3, 256, 256]
    stage 3    [B, 384,  16,  16]  finer places
    stage 4    [B, 768,   8,   8]  more meaning, but a small landslide is less than one cell
        average of stage 4                    -> linear layer  -> one landslide score per photo
        stage 3 + stage 4 enlarged to 16 x 16 -> tracing layer -> one tracing score per cell

Stage 3 gives the detail. Stage 4 takes part because the yes/no answer comes from it,
so it must learn the right place too.

The yes/no label alone allows any clue that works, such as a road beside the
landslide. The outline tells the model which place matters. It is only a training
target and never an input. For new photos the tracing layer is not used.
"""

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import convnext_tiny
from torchvision.models.convnext import LayerNorm2d

from landslide_detection.dataset import ImageLoadError
from landslide_detection.pretrained import IMAGENET_WEIGHTS
from landslide_detection.split import SplitRow
from landslide_detection.terrain import photo_window

GRID = 16  # Compare the tracing with the outline on 16 x 16 cells.
STAGE_3_LAYERS = 6  # The first 6 parts of ConvNeXt end with stage 3.
PHOTO_CHANNELS = 3  # A fourth channel, if there is one, is the outline.


class TracingConvNeXt(nn.Module):
    """One landslide score per photo, and a tracing when it is asked for."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        network = convnext_tiny(weights=IMAGENET_WEIGHTS if pretrained else None)
        self.features = network.features
        self.normalize, self.flatten, old_output = network.classifier
        self.output = nn.Linear(old_output.in_features, 1)
        # The tracing layer is one weighted sum per cell. It is created last, so the
        # other starting weights do not depend on it.
        middle = self.features[STAGE_3_LAYERS][0].normalized_shape[0]
        self.normalize_middle = LayerNorm2d(middle, eps=1e-6)
        self.tracer = nn.Conv2d(middle + old_output.in_features, 1, kernel_size=1)

    def forward(self, photos: torch.Tensor) -> torch.Tensor:
        return self._score(self.features(photos))

    def score_and_trace(self, photos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the scores [B] and the tracing scores [B, GRID, GRID]."""
        middle = self.features[:STAGE_3_LAYERS](photos)
        last = self.features[STAGE_3_LAYERS:](middle)
        cells = [
            F.interpolate(grids, size=(GRID, GRID), mode="bilinear", align_corners=False)
            for grids in (self.normalize_middle(middle), self.normalize(last))
        ]
        return self._score(last), self.tracer(torch.cat(cells, dim=1)).squeeze(1)

    def _score(self, grids: torch.Tensor) -> torch.Tensor:
        averages = grids.mean(dim=(2, 3), keepdim=True)
        return self.output(self.flatten(self.normalize(averages))).squeeze(1)


def load_outline(row: SplitRow, data_folder: Path, size: int) -> torch.Tensor:
    """Return [1, size, size]: 1 inside the landslide, 0 outside, on the same ground as the photo.

    A photo without a landslide has no file and gets zeros everywhere.
    """
    if row.label == 0:
        return torch.zeros(1, size, size)
    path = data_folder / "landslide" / "mask" / f"{row.sample_id}.png"
    outline = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.is_file() else None
    if outline is None:
        raise ImageLoadError(f"{path}: a landslide photo needs a readable outline")
    return photo_window((outline > 127).astype(np.float32), size)


def tracing_loss(tracing: torch.Tensor, outlines: torch.Tensor) -> torch.Tensor:
    """Compare tracing scores [B, GRID, GRID] with the share of each cell that is covered.

    The first part checks every cell of every photo. Most cells are empty, so it
    alone would accept an empty tracing. The Dice part prevents this: it measures
    the overlap for each landslide photo, where 1 - overlap is 0 for a perfect one.
    """
    cells = F.binary_cross_entropy_with_logits(tracing, outlines)
    landslide = outlines.sum(dim=(1, 2)) > 0
    if not landslide.any():
        return cells
    traced, true = torch.sigmoid(tracing[landslide]), outlines[landslide]
    overlap = 2 * (traced * true).sum(dim=(1, 2)) / (traced + true).sum(dim=(1, 2))
    return cells + (1 - overlap).mean()


def train_one_tracing_epoch(
    model: TracingConvNeXt,
    batches: DataLoader,
    prepare: Callable[[torch.Tensor], torch.Tensor],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    weight: float,
) -> tuple[float, float]:
    """Learn the label and the outline together: loss = label loss + weight x tracing loss.

    Each image holds the photo and its outline, so both had the same flips, turns
    and shifts. Return the average label loss and tracing loss per photo.
    """
    model.train()
    label_total = tracing_total = 0.0
    photos = 0
    for images, labels in batches:
        images, labels = images.to(device), labels.to(device)
        outlines = F.adaptive_avg_pool2d(images[:, PHOTO_CHANNELS:], GRID).squeeze(1)
        optimizer.zero_grad()
        scores, tracing = model.score_and_trace(prepare(images[:, :PHOTO_CHANNELS]))
        label_loss = F.binary_cross_entropy_with_logits(scores, labels)
        outline_loss = tracing_loss(tracing, outlines)
        loss = label_loss + weight * outline_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"The training loss became {loss.item()}")
        loss.backward()
        optimizer.step()
        label_total += label_loss.item() * len(labels)
        tracing_total += outline_loss.item() * len(labels)
        photos += len(labels)
    return label_total / photos, tracing_total / photos
