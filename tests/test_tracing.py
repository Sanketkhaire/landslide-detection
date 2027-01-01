"""Tests for the tracing head. The ConvNeXt starts from random weights, so nothing is downloaded."""

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.ops import StochasticDepth

from landslide_detection import tracing
from landslide_detection.dataset import ImageLoadError
from landslide_detection.split import SplitRow
from landslide_detection.tracing import (
    GRID,
    TracingConvNeXt,
    load_outline,
    tracing_loss,
    train_one_tracing_epoch,
)

CPU = torch.device("cpu")


def make_model():
    torch.manual_seed(0)
    return TracingConvNeXt(pretrained=False)


def keep(images):
    return images


def test_shapes_and_the_same_score_with_and_without_tracing():
    model, photos = make_model().eval(), torch.randn(2, 3, 256, 256)
    scores, trace = model.score_and_trace(photos)
    assert scores.shape == (2,) and trace.shape == (2, GRID, GRID)
    assert torch.equal(model(photos), scores)


def test_the_score_does_not_need_the_tracing_layer():
    model, photos = make_model().eval(), torch.randn(1, 3, 64, 64)
    before = model(photos)
    del model.tracer, model.normalize_middle
    assert torch.equal(model(photos), before)


def test_stage_3_and_stage_4_are_merged_on_16_x_16_cells():
    model, photo = make_model().eval(), torch.randn(1, 3, 256, 256)
    sizes, seen = {}, []
    for name, part in (("middle", 5), ("last", 7)):
        model.features[part].register_forward_hook(
            lambda _, inputs, grids, name=name: sizes.update({name: tuple(grids.shape[1:])})
        )
    model.tracer.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0][0]))
    model.score_and_trace(photo)

    assert sizes == {"middle": (384, 16, 16), "last": (768, 8, 8)}
    assert seen[0].shape == (384 + 768, 16, 16)
    # Every cell of stage 3 is new. Stage 4 only changes smoothly between its 8 cells.
    def detail(grids):
        return ((grids[:, :, 1:] - grids[:, :, :-1]).std() / grids.std()).item()

    assert detail(seen[0][:384]) > detail(seen[0][384:])


@pytest.mark.parametrize("stage", [slice(0, 384), slice(384, None)])
def test_the_outline_teaches_both_stages(stage):
    """With the other stage switched off, the tracing error still reaches the photo layers."""
    model = make_model().eval()
    with torch.no_grad():
        kept = model.tracer.weight[:, stage].clone()
        model.tracer.weight.zero_()
        model.tracer.weight[:, stage] = kept
    model.score_and_trace(torch.randn(1, 3, 64, 64))[1].sum().backward()
    assert model.features[0][0].weight.grad.abs().sum() > 0


def test_the_tracing_follows_the_place():
    """A change in the top right of the photo changes mostly the top right of the tracing."""
    model, photo = make_model().eval(), torch.randn(1, 3, 256, 256)
    changed = photo.clone()
    changed[:, :, :64, -64:] += 3
    difference = (model.score_and_trace(changed)[1] - model.score_and_trace(photo)[1]).abs()[0]
    assert difference[:4, -4:].mean() > 5 * difference[8:, :8].mean()
    assert difference[:4, -4:].mean() > 5 * difference[-4:, :4].mean()


def test_loss_of_known_tracings():
    outlines = torch.zeros(2, GRID, GRID)
    outlines[0, 4:8, 4:8] = 1  # 16 cells in the first photo, nothing in the second.
    perfect = (outlines * 2 - 1) * 20
    assert tracing_loss(perfect, outlines) == pytest.approx(0, abs=1e-5)

    # Undecided everywhere: each cell costs ln 2. The overlap is 2 x 8 / (128 + 16).
    undecided = tracing_loss(torch.zeros_like(outlines), outlines)
    assert undecided == pytest.approx(np.log(2) + 1 - 16 / 144, abs=1e-5)

    # An empty tracing is wrong in only 16 of 512 cells, but misses the landslide.
    empty = tracing_loss(torch.full_like(outlines, -6.0), outlines)
    assert empty == pytest.approx(16 / 512 * 6 + 1, abs=0.1)

    # Without a landslide there is no overlap to measure, only the cells.
    assert tracing_loss(torch.zeros(1, GRID, GRID), outlines[1:]) == pytest.approx(np.log(2))


def test_a_half_covered_cell_wants_a_half():
    outlines = torch.full((1, GRID, GRID), 0.5)
    trace = torch.zeros(1, GRID, GRID, requires_grad=True)
    torch.nn.functional.binary_cross_entropy_with_logits(trace, outlines).backward()
    assert trace.grad.abs().max() < 1e-7


def make_batches(count=8):
    """Random photos. In every second one a bright square marks the landslide."""
    generator = torch.Generator().manual_seed(0)
    images = torch.zeros(count, 4, 64, 64)
    images[:, :3] = torch.randn(count, 3, 64, 64, generator=generator)
    labels = torch.arange(count).remainder(2).float()
    images[1::2, 3, 8:24, 32:56] = 1
    images[1::2, :3, 8:24, 32:56] += 3
    return DataLoader(TensorDataset(images, labels), batch_size=4)


def test_the_model_never_sees_the_outline(monkeypatch):
    seen, wanted = [], []
    model = make_model()
    model.features[0].register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0]))
    real = tracing.tracing_loss
    monkeypatch.setattr(
        tracing, "tracing_loss", lambda trace, cells: wanted.append(cells) or real(trace, cells)
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    train_one_tracing_epoch(model, make_batches(), keep, optimizer, CPU, 0.25)

    images = torch.cat([images for images, _ in make_batches()])
    assert torch.equal(torch.cat(seen), images[:, :3])
    cells = torch.cat(wanted)
    assert cells.shape == (8, GRID, GRID)
    assert cells[1, 2:6, 8:14].min() == 1 and cells[1].sum() == 4 * 6 and cells[0].sum() == 0


def test_the_weight_decides_how_much_the_outline_counts():
    def tracer_gradient(weight):
        model = make_model()
        optimizer = torch.optim.SGD(model.parameters(), lr=0)
        batches = DataLoader(make_batches().dataset, batch_size=8)
        torch.manual_seed(1)  # ConvNeXt skips some layers at random during training.
        train_one_tracing_epoch(model, batches, keep, optimizer, CPU, weight)
        return model.tracer.weight.grad, model.output.weight.grad

    small, small_label = tracer_gradient(0.1)
    large, large_label = tracer_gradient(0.5)
    torch.testing.assert_close(5 * small, large, rtol=1e-3, atol=1e-7)
    torch.testing.assert_close(small_label, large_label)


def test_each_batch_starts_with_new_gradients():
    model = make_model()
    for layer in model.modules():
        if isinstance(layer, StochasticDepth):
            layer.p = 0.0  # Otherwise two equal batches give different gradients.
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    images, labels = next(iter(make_batches()))
    gradients = []
    for copies in (1, 3):
        batches = [(images, labels)] * copies
        train_one_tracing_epoch(model, batches, keep, optimizer, CPU, 0.25)
        gradients.append(model.output.weight.grad.clone())
    torch.testing.assert_close(gradients[0], gradients[1])


def test_training_improves_the_tracing():
    model, batches = make_model(), make_batches()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    losses = [
        train_one_tracing_epoch(model, batches, keep, optimizer, CPU, 1.0)[1] for _ in range(12)
    ]
    assert losses[-1] < 0.7 * losses[0]


def test_outline_files(tmp_path):
    folder = tmp_path / "landslide" / "mask"
    folder.mkdir(parents=True)
    outline = np.zeros((148, 188), np.uint8)  # 20 extra columns on each side of the square.
    outline[30:60, 70:90] = 255
    cv2.imwrite(str(folder / "df1.png"), outline)

    result = load_outline(SplitRow("df1", 1, "df1", "training"), tmp_path, 128)
    expected = torch.zeros(1, 128, 128)
    expected[:, 20:50, 40:60] = 1  # 10 pixels are cut from each side.
    torch.testing.assert_close(result, expected)

    assert load_outline(SplitRow("no1", 0, "no1", "training"), tmp_path, 32).max() == 0
    with pytest.raises(ImageLoadError, match="outline"):
        load_outline(SplitRow("df2", 1, "df2", "training"), tmp_path, 32)
