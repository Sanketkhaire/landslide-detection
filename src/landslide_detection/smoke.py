"""Smoke test: one learning step with a tiny CNN and made-up images.

Run it with: uv run python -m landslide_detection.smoke --device cpu

It shows that the training steps work together. It says nothing about
landslides, because the images are random numbers.
"""

import argparse
from dataclasses import dataclass

import torch
from torch import nn

from landslide_detection.device import DEVICE_NAMES, choose_device

BATCH_SIZE = 4
CHANNELS = 4  # Red, green, blue and DEM.
IMAGE_SIZE = 32
FILTERS = 8
LEARNING_RATE = 0.1


class SmokeTestError(Exception):
    """A part of the training step did not work."""


@dataclass(frozen=True)
class StepResult:
    """What happened during one learning step."""

    output_shape: tuple[int, ...]
    loss_before: float
    loss_after: float
    gradient_sizes: dict[str, float]  # Largest gradient in each group of weights.
    weight_changes: dict[str, float]  # Largest change in each group of weights.


class TinyCNN(nn.Module):
    """One small convolution. This is not the research model."""

    def __init__(self):
        super().__init__()
        self.convolution = nn.Conv2d(CHANNELS, FILTERS, kernel_size=3, padding=1)
        self.output = nn.Linear(FILTERS, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = torch.relu(self.convolution(images))
        averages = features.mean(dim=(2, 3))  # One number per filter.
        return self.output(averages).squeeze(1)  # One raw score (logit) per image.


def make_batch(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Create four random images and their labels (1 means landslide)."""
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(BATCH_SIZE, CHANNELS, IMAGE_SIZE, IMAGE_SIZE, generator=generator)
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
    return images, labels


def learning_step(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    optimizer: torch.optim.Optimizer,
) -> StepResult:
    """Predict, measure the error, find the gradients and update the weights."""
    loss_function = nn.BCEWithLogitsLoss()
    old_weights = {name: weight.detach().clone() for name, weight in model.named_parameters()}

    optimizer.zero_grad()  # Clear gradients left over from an earlier step.
    logits = model(images)  # 1. Forward pass: make predictions.
    loss = loss_function(logits, labels)  # 2. Loss: measure how wrong they are.
    loss.backward()  # 3. Backward pass: find a gradient for every weight.
    optimizer.step()  # 4. Update: move each weight a little.

    with torch.no_grad():
        loss_after = loss_function(model(images), labels)

    return StepResult(
        output_shape=tuple(logits.shape),
        loss_before=loss.item(),
        loss_after=loss_after.item(),
        gradient_sizes={
            name: 0.0 if weight.grad is None else weight.grad.abs().max().item()
            for name, weight in model.named_parameters()
        },
        weight_changes={
            name: (weight.detach() - old_weights[name]).abs().max().item()
            for name, weight in model.named_parameters()
        },
    )


def check_step(result: StepResult) -> None:
    """Raise one error that lists everything that went wrong."""
    problems = []
    if result.output_shape != (BATCH_SIZE,):
        problems.append(f"expected {BATCH_SIZE} scores, got shape {result.output_shape}")
    for name, loss in (("before", result.loss_before), ("after", result.loss_after)):
        if not torch.isfinite(torch.tensor(loss)):
            problems.append(f"the loss {name} the update is {loss}")
    # "not size > 0" also catches NaN, which "size == 0" would miss.
    for name, size in result.gradient_sizes.items():
        if not size > 0:
            problems.append(f"no usable gradient for {name}")
    for name, change in result.weight_changes.items():
        if not change > 0:
            problems.append(f"{name} did not change")
    if problems:
        raise SmokeTestError("Smoke test failed: " + "; ".join(problems))


def run(device: torch.device, seed: int = 0) -> StepResult:
    """Run and check one learning step on the chosen device."""
    torch.manual_seed(seed)  # Makes the starting weights repeatable.
    model = TinyCNN().to(device)
    images, labels = make_batch(seed)
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)
    result = learning_step(model, images.to(device), labels.to(device), optimizer)
    check_step(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one learning step on made-up images.")
    parser.add_argument("--device", choices=DEVICE_NAMES, default="cpu")
    device = choose_device(parser.parse_args().device)
    result = run(device)

    print(f"Device:            {device}")
    print(f"Input shape:       {(BATCH_SIZE, CHANNELS, IMAGE_SIZE, IMAGE_SIZE)}")
    print(f"Output shape:      {result.output_shape}")
    print(f"Loss before/after: {result.loss_before:.6f} / {result.loss_after:.6f}")
    print("Largest gradient and weight change:")
    for name, size in result.gradient_sizes.items():
        print(f"  {name:<20} {size:.6f}  {result.weight_changes[name]:.6f}")
    print("Smoke test passed. The images are random, so this says nothing about landslides.")


if __name__ == "__main__":
    main()
