"""Train the CNN on the training photos and check it on the validation photos.

Run it with: uv run python -m landslide_detection.train --version rgb_dem --seed 0

One epoch goes through all training photos once. After each epoch we measure
average precision (AP) on the validation photos. We keep the weights from the
best epoch and stop when the AP has not improved for a while.

This file never opens the test photos.
"""

import argparse
import csv
import json
import math
import platform
import random
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from landslide_detection.dataset import TERRAIN_FORMS, LandslideDataset, StoredPhotos
from landslide_detection.device import DEVICE_NAMES, choose_device
from landslide_detection.metrics import average_precision, best_cutoff, count_answers
from landslide_detection.model import LandslideCNN, SeparateDemCNN
from landslide_detection.normalization import Normalization, measure_normalization
from landslide_detection.pretrained import DEM_STARTS, LandslideConvNeXt, use_imagenet_colors
from landslide_detection.split import SplitRow, file_hash, find_pairs, load_split
from landslide_detection.transforms import TrainingAugmentation

# Each version hides some channels: 0 red, 1 green, 2 blue, 3 DEM.
HIDDEN_CHANNELS = {"rgb": (3,), "rgb_dem": (), "dem": (0, 1, 2)}
SCHEDULES = ("constant", "cosine")
MODELS = {"shared": LandslideCNN, "separate": SeparateDemCNN}  # How the DEM is read.
# Our own CNN, or ConvNeXt-Tiny: fine-tuned, with frozen layers, or from random weights.
NETWORKS = ("custom", "convnext", "convnext_frozen", "convnext_random")


@dataclass(frozen=True)
class Settings:
    """Everything we choose before a run."""

    version: str = "rgb_dem"
    seed: int = 0
    max_epochs: int = 50
    patience: int = 10  # Stop after this many epochs without a better AP.
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    schedule: str = "constant"  # How the learning rate changes; see learning_rate_at.
    convolutions: int = 1  # In each block of the model.
    dem_path: str = "shared"  # Read with the photo, or in its own path; see MODELS.
    terrain: str = "height"  # What the DEM channel holds; see TERRAIN_FORMS.
    network: str = "custom"  # See NETWORKS. ConvNeXt ignores convolutions and dem_path.
    dem_start: str = "zero"  # Only for ConvNeXt; see DEM_STARTS.
    training_share: float = 1.0  # Use only this share of the training photos.


@dataclass(frozen=True)
class EpochResult:
    epoch: int
    learning_rate: float
    training_loss: float
    validation_loss: float
    validation_ap: float
    seconds: float


@dataclass(frozen=True)
class Predictions:
    labels: list[int]
    probabilities: list[float]
    loss: float


class PrepareInput:
    """Normalize a batch, then fill the hidden channels with zeros."""

    def __init__(self, normalize: Normalization, version: str):
        self.normalize = normalize
        self.hidden = list(HIDDEN_CHANNELS[version])

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        images = self.normalize(images)  # A new tensor, so the original is safe.
        images[:, self.hidden] = 0
        return images


def make_model(settings: Settings) -> nn.Module:
    """Create the chosen model with its starting weights."""
    if settings.network == "custom":
        if settings.dem_start != "zero":
            raise ValueError("Only ConvNeXt has a DEM start")
        return MODELS[settings.dem_path](settings.convolutions)
    if settings.network not in NETWORKS:
        raise ValueError(f"Unknown network '{settings.network}'. Choose from {NETWORKS}.")
    return LandslideConvNeXt(
        pretrained=settings.network != "convnext_random",
        frozen=settings.network == "convnext_frozen",
        dem_start=settings.dem_start,
    )


def learning_rate_at(epoch: int, settings: Settings) -> float:
    """Return the learning rate for one epoch, counting from 1.

    "constant" never changes it. "cosine" starts at the full learning rate and
    lowers it slowly, then faster, then slowly again until it is almost 0.
    """
    if settings.schedule == "constant":
        return settings.learning_rate
    if settings.schedule == "cosine":
        finished = (epoch - 1) / settings.max_epochs  # Share of the run already done.
        return settings.learning_rate * (1 + math.cos(math.pi * finished)) / 2
    raise ValueError(f"Unknown schedule '{settings.schedule}'. Choose from {SCHEDULES}.")


def train_one_epoch(
    model: nn.Module,
    batches: DataLoader,
    prepare: Callable[[torch.Tensor], torch.Tensor],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Update the weights once per batch and return the average loss per photo."""
    loss_function = nn.BCEWithLogitsLoss()
    model.train()  # Batch norm uses the current batch.
    total_loss, photos = 0.0, 0
    for images, labels in batches:
        images, labels = prepare(images.to(device)), labels.to(device)
        optimizer.zero_grad()
        loss = loss_function(model(images), labels)
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"The training loss became {loss.item()}")
        loss.backward()
        optimizer.step()
        # The last batch is smaller, so weight each loss by its number of photos.
        total_loss += loss.item() * len(labels)
        photos += len(labels)
    return total_loss / photos


@torch.no_grad()  # No gradients, because nothing is learned here.
def predict(
    model: nn.Module,
    batches: DataLoader,
    prepare: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
) -> Predictions:
    """Predict every photo without changing the model."""
    model.eval()  # Batch norm uses its saved averages.
    all_scores, all_labels = [], []
    for images, labels in batches:
        all_scores.append(model(prepare(images.to(device))).cpu())
        all_labels.append(labels)
    # float64 keeps very confident predictions from rounding to exactly 1.
    scores, labels = torch.cat(all_scores).double(), torch.cat(all_labels).double()
    return Predictions(
        labels=labels.int().tolist(),
        probabilities=torch.sigmoid(scores).tolist(),
        loss=nn.functional.binary_cross_entropy_with_logits(scores, labels).item(),
    )


def fit(
    model: nn.Module,
    training: DataLoader,
    validation: DataLoader,
    prepare: Callable[[torch.Tensor], torch.Tensor],
    settings: Settings,
    device: torch.device,
    after_epoch: Callable[[EpochResult], None] = lambda result: None,
) -> EpochResult:
    """Train until the AP stops improving, then put the best weights back.

    Return the result of the best epoch.
    """
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    best, best_weights = None, None
    for epoch in range(1, settings.max_epochs + 1):
        start = time.perf_counter()
        learning_rate = learning_rate_at(epoch, settings)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        training_loss = train_one_epoch(model, training, prepare, optimizer, device)
        predictions = predict(model, validation, prepare, device)
        result = EpochResult(
            epoch=epoch,
            learning_rate=learning_rate,
            training_loss=training_loss,
            validation_loss=predictions.loss,
            validation_ap=average_precision(predictions.labels, predictions.probabilities),
            seconds=time.perf_counter() - start,
        )
        after_epoch(result)
        if best is None or result.validation_ap > best.validation_ap:
            best = result
            # clone() makes a real copy. Without it, later updates would change it.
            best_weights = {name: value.clone() for name, value in model.state_dict().items()}
        elif epoch - best.epoch >= settings.patience:
            break
    model.load_state_dict(best_weights)
    return best


def load_part(
    data_folder: Path, split_file: Path, part: str, terrain: str = "height"
) -> tuple[list[SplitRow], LandslideDataset]:
    """Collect the photos of one part of the split."""
    if part not in ("training", "validation"):
        raise ValueError(f"Training code must not open the '{part}' photos")
    pairs = {pair.sample_id: pair for group in find_pairs(data_folder).values() for pair in group}
    rows = [row for row in load_split(split_file) if row.part == part]
    dataset = LandslideDataset(
        [pairs[row.sample_id] for row in rows], [row.label for row in rows], terrain=terrain
    )
    return rows, dataset


def choose_photos(labels: Sequence[int], share: float, seed: int) -> list[int]:
    """Choose the positions of a random share of the photos, in their old order.

    Each class is reduced separately, so the landslide share stays the same. With
    the same seed, a smaller share only contains photos of the larger one.
    """
    if not 0 < share <= 1:
        raise ValueError(f"The training share must be above 0 and at most 1, got {share}")
    generator = random.Random(seed)
    chosen = []
    for label in (0, 1):
        positions = [i for i, value in enumerate(labels) if value == label]
        generator.shuffle(positions)
        chosen += positions[: max(1, round(len(positions) * share))]
    return sorted(chosen)


def run(
    settings: Settings,
    device: torch.device,
    data_folder: Path,
    split_file: Path,
    output: Path,
) -> dict:
    """Do one complete training run and save its record, predictions and weights."""
    output.mkdir(parents=True)  # Stops if the folder exists, so no run is overwritten.
    record = {
        "status": "started",  # Stays like this if the run fails.
        "settings": asdict(settings),
        "split_sha256": file_hash(split_file),
        "code": _code_version(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "computer": platform.platform(),
        "device": str(device),
    }
    _save_json(record, output / "record.json")
    start = time.perf_counter()

    training_rows, training_files = load_part(
        data_folder, split_file, "training", settings.terrain
    )
    chosen = choose_photos(
        [row.label for row in training_rows], settings.training_share, settings.seed
    )
    with (output / "training_photos.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("sample_id", "label"))
        writer.writerows((training_rows[i].sample_id, training_rows[i].label) for i in chosen)
    validation_rows, validation_files = load_part(
        data_folder, split_file, "validation", settings.terrain
    )
    training_photos = StoredPhotos(Subset(training_files, chosen), TrainingAugmentation())
    validation_photos = StoredPhotos(validation_files)
    normalize = measure_normalization(training_photos.images)  # Without augmentation.
    if settings.network != "custom":
        normalize = use_imagenet_colors(normalize)
    record["normalization"] = asdict(normalize)

    # The seed fixes the starting weights, the photo order and the augmentation.
    # Every version uses the same ones, so only the input channels differ.
    torch.manual_seed(settings.seed)
    model = make_model(settings).to(device)
    training = DataLoader(training_photos, settings.batch_size, shuffle=True)
    validation = DataLoader(validation_photos, settings.batch_size, shuffle=False)
    prepare = PrepareInput(normalize, settings.version)

    with (output / "history.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, list(EpochResult.__annotations__), lineterminator="\n")
        writer.writeheader()

        def after_epoch(result: EpochResult) -> None:
            writer.writerow(asdict(result))
            file.flush()  # Keeps the history even if a later epoch fails.
            print(
                f"epoch {result.epoch:>2}  learning rate {result.learning_rate:.6f}  training loss {result.training_loss:.4f}  "
                f"validation loss {result.validation_loss:.4f}  "
                f"validation AP {result.validation_ap:.4f}  {result.seconds:.1f} s",
                flush=True,
            )

        best = fit(model, training, validation, prepare, settings, device, after_epoch)

    predictions = predict(model, validation, prepare, device)  # With the best weights.
    with (output / "validation_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("sample_id", "label", "probability"))
        for row, probability in zip(validation_rows, predictions.probabilities, strict=True):
            writer.writerow((row.sample_id, row.label, probability))
    torch.save(model.state_dict(), output / "weights.pt")

    cutoff = best_cutoff(predictions.labels, predictions.probabilities)
    counts = count_answers(predictions.labels, predictions.probabilities, cutoff)
    record |= {
        "status": "finished",
        "best_epoch": best.epoch,
        "validation": {
            "ap": average_precision(predictions.labels, predictions.probabilities),
            "cutoff": cutoff,
            "accuracy": counts.accuracy,
            "precision": counts.precision,
            "recall": counts.recall,
            "f1": counts.f1,
            **asdict(counts),
        },
        "seconds": time.perf_counter() - start,
    }
    _save_json(record, output / "record.json")
    return record


def run_name(settings: Settings) -> str:
    """Name a run after its version, its seed and every setting that is not the default."""
    changes = [
        f"{name}-{value}"
        for name, value in asdict(settings).items()
        if name not in ("version", "seed") and value != getattr(Settings, name)
    ]
    return "_".join([settings.version, *changes, f"seed{settings.seed}"])


def _save_json(content: dict, path: Path) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n")


def _code_version() -> dict:
    """Record the Git commit, and whether files changed since that commit."""

    def git(*arguments: str) -> str:
        result = subprocess.run(
            ["git", *arguments], cwd=Path(__file__).parent, capture_output=True, text=True
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"

    return {"commit": git("rev-parse", "HEAD"), "uncommitted_changes": git("status", "--short")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the CNN once.")
    parser.add_argument("--version", choices=HIDDEN_CHANNELS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--schedule", choices=SCHEDULES, default=Settings.schedule)
    parser.add_argument("--convolutions", type=int, choices=(1, 2), default=1)
    parser.add_argument("--dem-path", choices=MODELS, default=Settings.dem_path)
    parser.add_argument("--terrain", choices=TERRAIN_FORMS, default=Settings.terrain)
    parser.add_argument("--network", choices=NETWORKS, default=Settings.network)
    parser.add_argument("--dem-start", choices=DEM_STARTS, default=Settings.dem_start)
    parser.add_argument("--training-share", type=float, default=Settings.training_share)
    parser.add_argument("--learning-rate", type=float, default=Settings.learning_rate)
    parser.add_argument("--max-epochs", type=int, default=Settings.max_epochs)
    parser.add_argument("--device", choices=DEVICE_NAMES, default="auto")
    parser.add_argument(
        "--data", type=Path, default=Path("data/raw/bijie/Bijie-landslide-dataset")
    )
    parser.add_argument("--split", type=Path, default=Path("splits/split.csv"))
    parser.add_argument("--output", type=Path, help="new folder for the results")
    options = parser.parse_args()

    settings = Settings(
        version=options.version,
        seed=options.seed,
        max_epochs=options.max_epochs,
        schedule=options.schedule,
        convolutions=options.convolutions,
        dem_path=options.dem_path,
        terrain=options.terrain,
        network=options.network,
        dem_start=options.dem_start,
        training_share=options.training_share,
        learning_rate=options.learning_rate,
    )
    output = options.output or Path("runs") / run_name(settings)
    device = choose_device(options.device)
    record = run(settings, device, options.data, options.split, output)

    print(f"Best epoch {record['best_epoch']}, {record['seconds'] / 60:.1f} minutes in total")
    for name, value in record["validation"].items():
        print(f"  {name:<13}{value:.4f}" if isinstance(value, float) else f"  {name:<13}{value}")
    print(f"Saved in {output}")


if __name__ == "__main__":
    main()
