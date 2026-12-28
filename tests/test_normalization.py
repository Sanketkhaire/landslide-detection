"""Tests for normalization, using small made-up images."""

import pytest
import torch

from landslide_detection.normalization import Normalization, measure_normalization


def make_images(count: int = 5) -> list[torch.Tensor]:
    """Images whose brightness and channel ranges differ, like real photos."""
    generator = torch.Generator().manual_seed(0)
    ranges = torch.tensor([255.0, 100.0, 50.0, 10.0]).view(4, 1, 1)
    return [torch.rand(4, 6, 6, generator=generator) * ranges + 9 * i for i in range(count)]


def test_example_worked_out_by_hand():
    normalize = Normalization(averages=(100.0,), spreads=(50.0,))

    result = normalize(torch.tensor([[[150.0, 100.0, 50.0]]]))

    assert result.flatten().tolist() == [1.0, 0.0, -1.0]


def test_measures_average_and_spread_by_hand():
    # Four pixels: 2, 4, 6, 8. Average 5. Squared distances 9, 1, 1, 9 average to 5.
    images = [torch.tensor([[[2.0, 4.0]]]), torch.tensor([[[6.0, 8.0]]])]

    result = measure_normalization(images)

    assert result.averages == pytest.approx((5.0,))
    assert result.spreads == pytest.approx((5**0.5,))


def test_measured_images_end_with_average_0_and_spread_1():
    images = make_images()
    normalize = measure_normalization(images)

    pixels = torch.stack([normalize(image) for image in images]).transpose(0, 1).flatten(1)

    assert torch.allclose(pixels.mean(dim=1), torch.zeros(4), atol=1e-4)
    assert torch.allclose(pixels.std(dim=1, correction=0), torch.ones(4), atol=1e-4)


def test_other_images_keep_the_measured_numbers():
    normalize = Normalization(averages=(100.0,), spreads=(50.0,))

    # A bright validation photo must stay bright, not be moved to average 0.
    assert normalize(torch.full((1, 2, 2), 200.0)).mean() == 2


def test_a_batch_gives_the_same_result_as_single_images():
    images = make_images()
    normalize = measure_normalization(images)

    batch = normalize(torch.stack(images))

    assert torch.equal(batch, torch.stack([normalize(image) for image in images]))


def test_original_image_is_not_changed():
    image = make_images(1)[0]
    copy = image.clone()

    measure_normalization([image])(image)

    assert torch.equal(image, copy)


@pytest.mark.parametrize("rounding_error", [0, 0.0001])
def test_constant_channel_raises_an_error(rounding_error):
    images = make_images()
    for image in images:
        image[3] = 100
        image[3, 0] += rounding_error  # Resizing can leave tiny differences like this.

    with pytest.raises(ValueError, match="same value everywhere"):
        measure_normalization(images)


def test_no_images_raises_an_error():
    with pytest.raises(ValueError, match="at least one image"):
        measure_normalization([])


def test_wrong_number_of_channels_raises_an_error():
    normalize = Normalization(averages=(1.0, 1.0), spreads=(1.0, 1.0))

    with pytest.raises(ValueError, match="Expected 2 channels, got 1"):
        normalize(torch.zeros(1, 2, 2))
