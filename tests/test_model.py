"""Tests for the custom CNNs. All images are made up."""

import math

import pytest
import torch

from landslide_detection.model import LandslideCNN, SeparateDemCNN, make_block
from landslide_detection.smoke import learning_step


def make_model(convolutions: int = 1) -> LandslideCNN:
    torch.manual_seed(0)
    return LandslideCNN(convolutions)


def make_separate_model(convolutions: int = 1) -> SeparateDemCNN:
    torch.manual_seed(0)
    return SeparateDemCNN(convolutions)


def make_images(count: int, size: int = 256) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.randn(count, 4, size, size, generator=generator)


def block_that_copies_its_input() -> torch.nn.Sequential:
    """A one-channel block whose filter returns the center pixel unchanged."""
    block = make_block(1, 1)
    with torch.no_grad():
        block[0].weight.zero_()
        block[0].weight[0, 0, 1, 1] = 1
    return block


@pytest.mark.parametrize("convolutions", [1, 2])
def test_each_block_halves_the_grid_and_doubles_the_channels(convolutions):
    model = make_model(convolutions)
    values = make_images(2)
    shapes = []
    for block in model.blocks:
        values = block(values)
        shapes.append(tuple(values.shape))

    assert shapes == [(2, 32, 128, 128), (2, 64, 64, 64), (2, 128, 32, 32), (2, 256, 16, 16)]


@pytest.mark.parametrize("count", [1, 3])
def test_one_score_per_image(count):
    model = make_model().eval()

    assert model(make_images(count)).shape == (count,)


def test_number_of_weights():
    filters = 4 * 9 * 32 + 32 * 9 * 64 + 64 * 9 * 128 + 128 * 9 * 256
    batch_norm = 2 * (32 + 64 + 128 + 256)  # One scale and one shift per channel.
    linear = 256 + 1

    total = sum(weight.numel() for weight in make_model().parameters())

    assert total == filters + batch_norm + linear == 389_441


def test_number_of_weights_with_two_convolutions():
    first = 4 * 9 * 32 + 32 * 9 * 64 + 64 * 9 * 128 + 128 * 9 * 256
    second = 32 * 9 * 32 + 64 * 9 * 64 + 128 * 9 * 128 + 256 * 9 * 256
    batch_norm = 2 * 2 * (32 + 64 + 128 + 256)
    linear = 256 + 1

    total = sum(weight.numel() for weight in make_model(2).parameters())

    assert total == first + second + batch_norm + linear == 1_173_761


def test_layers_of_a_block_with_two_convolutions():
    names = [type(layer).__name__ for layer in make_block(4, 32, convolutions=2)]

    assert names == ["Conv2d", "BatchNorm2d", "ReLU"] * 2 + ["MaxPool2d"]


def test_block_matches_the_example_worked_out_by_hand():
    pixels = torch.tensor([[[[5.0, 1.0], [3.0, 7.0]]]])

    result = block_that_copies_its_input()(pixels)

    # Average 4, spread sqrt(5). The largest value is (7 - 4) / sqrt(5) = 1.34.
    assert result.shape == (1, 1, 1, 1)
    assert result.item() == pytest.approx(3 / math.sqrt(5), abs=1e-4)


def test_block_turns_values_below_the_average_into_zero():
    # The left square is above the average of 0 and the right square is below it.
    pixels = torch.tensor([[[[5.0, 1.0, -5.0, -1.0], [3.0, 7.0, -3.0, -7.0]]]])

    result = block_that_copies_its_input()(pixels)

    assert result.flatten().tolist() == pytest.approx([7 / math.sqrt(21), 0.0], abs=1e-4)


def test_score_is_a_weighted_sum_of_the_averages():
    model = make_model().eval()
    images = make_images(2)
    with torch.no_grad():
        averages = model.blocks(images).flatten(2).mean(dim=2)
        expected = averages @ model.output.weight[0] + model.output.bias

        assert torch.allclose(model(images), expected, atol=1e-5)


@pytest.mark.parametrize("channel", range(4))
def test_every_input_channel_changes_the_score(channel):
    model = make_model().eval()
    images = make_images(1)
    changed = images.clone()
    changed[:, channel] += 1

    with torch.no_grad():
        assert not torch.allclose(model(images), model(changed), atol=1e-4)


def test_other_images_do_not_change_a_score_during_evaluation():
    model = make_model().eval()
    images = make_images(3)

    with torch.no_grad():
        assert torch.allclose(model(images)[:1], model(images[:1]), atol=1e-5)


@pytest.mark.parametrize("convolutions", [1, 2])
def test_one_learning_step_reaches_every_weight(convolutions):
    model = make_model(convolutions)
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)

    result = learning_step(model, make_images(4), labels, optimizer)

    assert math.isfinite(result.loss_before)
    assert result.loss_after < result.loss_before
    assert all(0 < size < math.inf for size in result.gradient_sizes.values())
    assert all(0 < change < math.inf for change in result.weight_changes.values())


def test_an_all_zero_dem_channel_still_works():
    model = make_model()
    images = make_images(4)
    images[:, 3] = 0
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0])

    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(images), labels)
    loss.backward()

    assert math.isfinite(loss.item())
    # Zero input gives zero gradient, so the DEM weights learn nothing from the labels.
    dem_gradient = model.blocks[0][0].weight.grad[:, 3]
    assert dem_gradient.abs().max() == 0


def test_same_seed_gives_the_same_starting_weights():
    first, second = make_model(), make_model()

    for one, other in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.equal(one, other)


@pytest.mark.parametrize("convolutions", [1, 2])
def test_separate_paths_keep_the_same_positions_until_they_join(convolutions):
    model = make_separate_model(convolutions)
    images = make_images(2)

    photo_grids, dem_grids = model.photo_path(images[:, :3]), model.dem_path(images[:, 3:])
    joined = model.joined_block(torch.cat((photo_grids, dem_grids), dim=1))

    assert photo_grids.shape == (2, 128, 32, 32)
    assert dem_grids.shape == (2, 64, 32, 32)
    assert joined.shape == (2, 256, 16, 16)
    assert model(images).shape == (2,)


def test_number_of_weights_with_a_separate_dem_path():
    photo = 3 * 9 * 32 + 32 * 9 * 32 + 32 * 9 * 64 + 64 * 9 * 64 + 64 * 9 * 128 + 128 * 9 * 128
    dem = 1 * 9 * 16 + 16 * 9 * 16 + 16 * 9 * 32 + 32 * 9 * 32 + 32 * 9 * 64 + 64 * 9 * 64
    joined = (128 + 64) * 9 * 256 + 256 * 9 * 256
    batch_norm = 2 * 2 * (32 + 64 + 128 + 16 + 32 + 64 + 256)
    linear = 256 + 1

    total = sum(weight.numel() for weight in make_separate_model(2).parameters())

    assert total == photo + dem + joined + batch_norm + linear == 1_392_945


def test_separate_model_joins_photo_grids_first_and_averages_at_the_end():
    model = make_separate_model().eval()
    images = make_images(2)
    with torch.no_grad():
        grids = [model.photo_path(images[:, :3]), model.dem_path(images[:, 3:])]
        averages = model.joined_block(torch.cat(grids, dim=1)).flatten(2).mean(dim=2)
        expected = averages @ model.output.weight[0] + model.output.bias

        assert torch.allclose(model(images), expected, atol=1e-5)


@pytest.mark.parametrize("channel", range(4))
def test_every_input_channel_changes_the_score_of_the_separate_model(channel):
    model = make_separate_model().eval()
    images = make_images(1)
    changed = images.clone()
    changed[:, channel] += 1

    with torch.no_grad():
        assert not torch.allclose(model(images), model(changed), atol=1e-4)


def test_separate_model_can_tell_where_the_terrain_is():
    # The same DEM square is placed on a photo square, then away from it.
    model = make_separate_model().eval()
    together, apart = torch.zeros(1, 4, 256, 256), torch.zeros(1, 4, 256, 256)
    together[:, :3, 64:96, 64:96] = apart[:, :3, 64:96, 64:96] = 3
    together[:, 3, 64:96, 64:96] = 3
    apart[:, 3, 160:192, 160:192] = 3

    with torch.no_grad():
        assert abs(model(together) - model(apart)).item() > 1e-4


@pytest.mark.parametrize("convolutions", [1, 2])
def test_one_learning_step_reaches_every_weight_of_the_separate_model(convolutions):
    model = make_separate_model(convolutions)
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)

    result = learning_step(model, make_images(4), labels, optimizer)

    assert result.loss_after < result.loss_before
    assert all(0 < size < math.inf for size in result.gradient_sizes.values())
    assert all(0 < change < math.inf for change in result.weight_changes.values())


def test_a_hidden_dem_adds_nothing_to_the_separate_model():
    # After training on zeros, the DEM path must still give only zeros.
    model = make_separate_model(2)
    images = make_images(4, size=64)
    images[:, 3] = 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    for _ in range(3):
        optimizer.zero_grad()
        model(images).square().mean().backward()
        optimizer.step()

    for mode in (True, False):
        assert model.train(mode).dem_path(images[:, 3:]).abs().max() == 0
