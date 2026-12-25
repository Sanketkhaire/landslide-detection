"""Tests for the device choice and the tiny learning step."""

import math
from dataclasses import replace

import pytest
import torch

from landslide_detection.device import choose_device
from landslide_detection.smoke import (
    LEARNING_RATE,
    SmokeTestError,
    TinyCNN,
    check_step,
    learning_step,
    make_batch,
    run,
)

CPU = torch.device("cpu")


def test_one_learning_step_works():
    result = run(CPU)

    assert result.output_shape == (4,)
    assert math.isfinite(result.loss_before)
    assert set(result.gradient_sizes) == {
        "convolution.weight",
        "convolution.bias",
        "output.weight",
        "output.bias",
    }
    assert all(size > 0 for size in result.gradient_sizes.values())
    assert all(change > 0 for change in result.weight_changes.values())


def test_one_step_lowers_the_loss_on_the_same_images():
    result = run(CPU)

    assert result.loss_after < result.loss_before


def test_update_is_learning_rate_times_gradient():
    torch.manual_seed(0)
    model = TinyCNN()
    old_weights = [weight.detach().clone() for weight in model.parameters()]
    images, labels = make_batch()

    learning_step(model, images, labels, torch.optim.SGD(model.parameters(), lr=LEARNING_RATE))

    for old, weight in zip(old_weights, model.parameters(), strict=True):
        assert torch.allclose(weight.detach(), old - LEARNING_RATE * weight.grad)


def test_gradients_from_an_earlier_step_are_cleared():
    images, labels = make_batch()
    results = []
    for leftover in (None, 100.0):
        torch.manual_seed(0)
        model = TinyCNN()
        if leftover is not None:
            for weight in model.parameters():
                weight.grad = torch.full_like(weight, leftover)
        optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
        results.append(learning_step(model, images, labels, optimizer))

    assert results[0] == results[1]


def test_same_seed_gives_the_same_result():
    assert run(CPU, seed=3) == run(CPU, seed=3)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"output_shape": (4, 1)}, "expected 4 scores"),
        ({"loss_before": math.nan}, "loss before"),
        ({"loss_after": math.inf}, "loss after"),
        ({"gradient_sizes": {"output.bias": 0.0}}, "no usable gradient for output.bias"),
        ({"gradient_sizes": {"output.bias": math.nan}}, "no usable gradient for output.bias"),
        ({"weight_changes": {"output.bias": 0.0}}, "output.bias did not change"),
    ],
)
def test_check_reports_a_broken_step(change, message):
    broken = replace(run(CPU), **change)

    with pytest.raises(SmokeTestError, match=message):
        check_step(broken)


def test_cpu_is_always_available():
    assert choose_device("cpu") == CPU


def test_auto_falls_back_to_the_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    assert choose_device("auto") == CPU


def test_unavailable_device_raises_an_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="'cuda' is not available"):
        choose_device("cuda")


def test_unknown_device_raises_an_error():
    with pytest.raises(ValueError, match="Unknown device"):
        choose_device("gpu")
