"""Tests for ConvNeXt-Tiny. They use random weights, so nothing is downloaded."""

import pytest
import torch
from torch import nn
from torchvision.models import convnext_tiny

from landslide_detection import pretrained
from landslide_detection.normalization import Normalization
from landslide_detection.pretrained import (
    DEM_STARTS,
    IMAGENET_WEIGHTS,
    LandslideConvNeXt,
    add_dem_channel,
    use_imagenet_colors,
)


def make_model(frozen: bool = False) -> LandslideConvNeXt:
    torch.manual_seed(0)
    return LandslideConvNeXt(pretrained=False, frozen=frozen)


def make_images(count: int = 2) -> torch.Tensor:
    return torch.randn(count, 4, 64, 64, generator=torch.Generator().manual_seed(1))


def train_once(model: nn.Module) -> dict[str, bool]:
    """Do one update and return which weights changed."""
    before = {name: weight.clone() for name, weight in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    model.train()
    nn.BCEWithLogitsLoss()(model(make_images()), torch.tensor([0.0, 1.0])).backward()
    optimizer.step()
    return {name: not torch.equal(weight, before[name]) for name, weight in model.named_parameters()}


@pytest.mark.parametrize("count", [1, 3])
def test_one_score_per_image(count):
    assert make_model().eval()(make_images(count)).shape == (count,)


def test_number_of_weights():
    original = 28_589_128
    old_output, new_output = 768 * 1000 + 1000, 768 + 1
    dem_filters = 96 * 4 * 4  # 96 filters of 4 x 4 pixels.

    total = sum(weight.numel() for weight in make_model().parameters())

    assert total == original - old_output + new_output + dem_filters == 27_822_433


def test_new_channel_keeps_the_photo_part_and_starts_without_the_dem():
    torch.manual_seed(0)
    network = convnext_tiny().eval()
    images = make_images()
    expected = network(images[:, :3])

    add_dem_channel(network)

    assert torch.allclose(network(images), expected, atol=1e-5)
    images[:, 3] = 100  # A different DEM changes nothing yet.
    assert torch.allclose(network(images), expected, atol=1e-5)


def test_dem_weights_can_start_as_the_average_of_the_photo_weights():
    torch.manual_seed(0)
    network = convnext_tiny().eval()
    red, green, blue = network.features[0][0].weight.detach().clone().unbind(dim=1)
    images = make_images()
    images[:, 3] = 0
    expected = network(images[:, :3])

    add_dem_channel(network, "photo")

    weights = network.features[0][0].weight
    assert torch.allclose(weights[:, 3], (red + green + blue) / 3)
    assert torch.equal(weights[:, :3], torch.stack([red, green, blue], dim=1))
    assert torch.allclose(network(images), expected, atol=1e-5)  # An empty DEM adds nothing.
    images[:, 3] = 1
    assert not torch.allclose(network(images), expected, atol=1e-2)


def test_unknown_dem_start_raises_an_error():
    with pytest.raises(ValueError, match="Unknown DEM start 'gray'"):
        LandslideConvNeXt(pretrained=False, dem_start="gray")


def test_dem_start_does_not_change_photo_only_training():
    """Photo-only runs fill the DEM channel with zeros, so both starts must be equal."""
    images = make_images()
    images[:, 3] = 0
    results = []
    for start in DEM_STARTS:
        torch.manual_seed(0)
        model = LandslideConvNeXt(pretrained=False, dem_start=start)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        for _ in range(2):
            optimizer.zero_grad()
            nn.BCEWithLogitsLoss()(model(images), torch.tensor([0.0, 1.0])).backward()
            optimizer.step()
        results.append(model.eval()(images))

    assert torch.equal(results[0], results[1])


def test_scores_match_the_original_network_except_for_the_last_layer():
    torch.manual_seed(0)
    original = convnext_tiny().eval()
    model = make_model().eval()  # The same seed gives the same starting weights.
    images = make_images()
    with torch.no_grad():
        model.output.weight.copy_(original.classifier[2].weight[:1])
        model.output.bias.copy_(original.classifier[2].bias[:1])

    assert torch.allclose(model(images), original(images[:, :3])[:, 0], atol=1e-5)


def test_fine_tuning_changes_every_layer_and_starts_using_the_dem():
    model = make_model()
    changed = train_once(model)

    assert changed["features.0.0.weight"] and changed["output.weight"]
    assert sum(changed.values()) > 0.9 * len(changed)  # A few layers are skipped at random.
    assert (model.features[0][0].weight[:, 3] != 0).any()


def test_frozen_model_only_changes_its_last_layer():
    model = make_model(frozen=True)

    changed = train_once(model)

    assert {name for name, value in changed.items() if value} == {"output.weight", "output.bias"}


def test_frozen_layers_give_the_same_answer_in_training_mode():
    model = make_model(frozen=True)
    images = make_images()

    assert torch.equal(model.train()(images), model.eval()(images))
    assert model.train().training and not model.features.training
    assert make_model().train().features.training


@pytest.mark.parametrize(("option", "expected"), [(True, IMAGENET_WEIGHTS), (False, None)])
def test_pretrained_weights_are_loaded_only_when_asked(monkeypatch, option, expected):
    asked = []

    def remember(weights):
        asked.append(weights)
        return convnext_tiny()

    monkeypatch.setattr(pretrained, "convnext_tiny", remember)
    LandslideConvNeXt(pretrained=option)

    assert asked == [expected]


def test_photo_uses_imagenet_colors_and_dem_keeps_its_own():
    result = use_imagenet_colors(Normalization((1.0, 2.0, 3.0, 4.0), (5.0, 6.0, 7.0, 8.0)))

    transform = IMAGENET_WEIGHTS.transforms()
    assert result.averages[:3] == pytest.approx([255 * value for value in transform.mean])
    assert result.spreads[:3] == pytest.approx([255 * value for value in transform.std])
    assert (result.averages[3], result.spreads[3]) == (4.0, 8.0)
