"""Train and check one design on all 5 folds.

Example: uv run python -m landslide_detection.crossval --channels slope curvature

For each fold, a new model learns from the other four folds. It always trains for
the same number of epochs. The final model is the average of the weights after
each of the last 10 epochs (stochastic weight averaging, SWA). So the validation
photos do not choose the epoch, and one lucky epoch cannot raise the score.

--dem-mode decides which terrain each photo gets:
    real        its own
    shuffled    that of another photo from the same side (training or validation)
    none        no terrain at all

If terrain really helps, "real" must beat "shuffled" and "none".
This file never opens the test photos.
"""

import argparse
import csv
import json
import random
import statistics
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel, update_bn
from torch.utils.data import DataLoader, Dataset

from landslide_detection.dataset import IMAGE_SIZE, read_dem, read_rgb, resize
from landslide_detection.device import DEVICE_NAMES, choose_device
from landslide_detection.folds import FOLDS, load_folds
from landslide_detection.ledger import add_line
from landslide_detection.metrics import average_precision, recall_at_false_alarms
from landslide_detection.model import LandslideCNN
from landslide_detection.normalization import Normalization, measure_normalization
from landslide_detection.pairing import ImagePair
from landslide_detection.pretrained import IMAGENET_AVERAGES, IMAGENET_SPREADS
from landslide_detection.split import SplitRow, file_hash, find_pairs
from landslide_detection.terrain import BLUR, MAP_NAMES, MAP_SIZE, photo_window, terrain_maps
from landslide_detection.tracing import TracingConvNeXt, load_outline, train_one_tracing_epoch
from landslide_detection.train import predict, train_one_epoch
from landslide_detection.transforms import TrainingAugmentation

PHOTO = "photo"
DEM_MODES = ("none", "real", "shuffled")
NETWORKS = ("custom", "convnext")  # Our own CNN, or ConvNeXt-Tiny from ImageNet weights.
FALSE_ALARM_SHARES = (0.01, 0.05, 0.10)


@dataclass(frozen=True)
class CvSettings:
    """Everything we choose before a run."""

    channels: tuple[str, ...]  # "photo" and names from MAP_NAMES.
    dem_mode: str = "real"
    seed: int = 0
    epochs: int = 40
    averaged_epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    convolutions: int = 2
    dem_blur: float = BLUR
    network: str = "custom"
    max_shift: float = 0.1  # Largest random shift, as a share of the photo.
    tracing: float = 0.0  # Weight of the tracing loss; 0 means no tracing. See tracing.py.

    def __post_init__(self):
        unknown = set(self.channels) - {PHOTO, *MAP_NAMES}
        if unknown or len(set(self.channels)) != len(self.channels):
            raise ValueError(f"Channels must be different names from {(PHOTO, *MAP_NAMES)}")
        if self.dem_mode not in DEM_MODES:
            raise ValueError(f"Unknown DEM mode '{self.dem_mode}'. Choose from {DEM_MODES}.")
        if not self.has_photo and not self.maps:
            raise ValueError("The model needs a photo or terrain")
        if not 1 <= self.averaged_epochs <= self.epochs:
            raise ValueError("The averaged epochs must be between 1 and all epochs")
        if self.network not in NETWORKS:
            raise ValueError(f"Unknown network '{self.network}'. Choose from {NETWORKS}.")
        if self.network == "convnext" and (self.maps or not self.has_photo):
            raise ValueError("Here ConvNeXt reads only the photo")
        if self.tracing < 0 or (self.tracing > 0 and self.network != "convnext"):
            raise ValueError("Tracing needs ConvNeXt and a weight above 0")

    @property
    def has_photo(self) -> bool:
        return PHOTO in self.channels

    @property
    def maps(self) -> tuple[str, ...]:
        """The terrain maps the model really reads."""
        if self.dem_mode == "none":
            return ()
        return tuple(name for name in self.channels if name != PHOTO)


class Examples(Dataset):
    """Images that are already in memory, with their labels."""

    def __init__(self, images: Sequence[torch.Tensor], labels: Sequence[int], transform=None):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(self.labels[index], dtype=torch.float32)


def load_image(pair: ImagePair, settings: CvSettings) -> torch.Tensor:
    """Stack the photo (if used) and the chosen terrain maps of one place."""
    parts = []
    if settings.has_photo:
        parts.append(photo_window(read_rgb(pair.rgb_path), IMAGE_SIZE))
    if settings.maps:
        maps = terrain_maps(read_dem(pair.dem_path), settings.dem_blur)
        maps = maps[[MAP_NAMES.index(name) for name in settings.maps]]
        if settings.has_photo and MAP_SIZE != IMAGE_SIZE:  # All channels need one size.
            maps = resize(maps.permute(1, 2, 0).numpy(), IMAGE_SIZE)
        parts.append(maps)
    return torch.cat(parts)


def choose_partners(
    groups: Sequence[str], seed: int, labels: Sequence[int] | None = None
) -> list[int]:
    """Choose another photo for each photo, so that each one is used exactly once.

    Overlapping photos show the same ground, so they are never partners. With
    labels, partners also have the same class. That is only a diagnosis for
    trained models: it uses the correct answers.
    """
    if labels is None:
        labels = [0] * len(groups)
    generator = random.Random(seed)
    partners = [0] * len(groups)
    for label in sorted(set(labels)):
        members = [i for i, value in enumerate(labels) if value == label]
        order = members.copy()
        for _ in range(10_000):  # About one try in three works, less often with many overlaps.
            generator.shuffle(order)
            if all(groups[a] != groups[b] for a, b in zip(members, order, strict=True)):
                break
        else:
            raise ValueError("Could not give every photo a partner from another group")
        for a, b in zip(members, order, strict=True):
            partners[a] = b
    return partners


def swap_terrain(
    images: Sequence[torch.Tensor], partners: Sequence[int], first_map: int
) -> list[torch.Tensor]:
    """Give each image the terrain of its partner. The photo channels stay."""
    return [
        torch.cat((image[:first_map], images[partner][first_map:]))
        for image, partner in zip(images, partners, strict=True)
    ]


def scores_of(labels: Sequence[int], scores: Sequence[float]) -> dict[str, float]:
    """Measure one fold: AP, and recall with a limited number of false alarms."""
    return {"ap": average_precision(labels, scores)} | {
        f"recall_at_{share * 100:.0f}pct": recall_at_false_alarms(labels, scores, share)
        for share in FALSE_ALARM_SHARES
    }


def summarize(folds: Sequence[dict[str, float]]) -> dict[str, float]:
    """Return the average over the folds, and the spread (SD) of the AP."""
    summary = {f"{name}_mean": statistics.mean(f[name] for f in folds) for name in folds[0]}
    summary["ap_sd"] = statistics.stdev(f["ap"] for f in folds) if len(folds) > 1 else 0.0
    return summary


def train_fold(
    settings: CvSettings,
    training: Examples,
    validation: Examples,
    device: torch.device,
) -> tuple[torch.nn.Module, Normalization, list[dict]]:
    """Train one model for a fixed number of epochs and average its last weights.

    For tracing, the training images hold the outline as a fourth channel. The
    validation images never do.
    """
    if settings.network == "convnext":
        normalize = Normalization(IMAGENET_AVERAGES, IMAGENET_SPREADS)
    else:
        normalize = measure_normalization(training.images)  # Without augmentation.
    torch.manual_seed(settings.seed)  # Starting weights, photo order and augmentation.
    if settings.network == "convnext":
        model = TracingConvNeXt().to(device)
    else:
        model = LandslideCNN(settings.convolutions, channels=len(training.images[0])).to(device)
    average = AveragedModel(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    batches = DataLoader(training, settings.batch_size, shuffle=True)
    history = []
    for epoch in range(1, settings.epochs + 1):
        start = time.perf_counter()
        losses = {}
        if settings.tracing > 0:
            losses["training_loss"], losses["tracing_loss"] = train_one_tracing_epoch(
                model, batches, normalize, optimizer, device, settings.tracing
            )
        else:
            losses["training_loss"] = train_one_epoch(model, batches, normalize, optimizer, device)
        # Only to look at later. Nothing below depends on this number.
        now = predict(model, DataLoader(validation, 64), normalize, device)
        history.append(
            {
                "epoch": epoch,
                **losses,
                "validation_ap": average_precision(now.labels, now.probabilities),
                "seconds": time.perf_counter() - start,
            }
        )
        if epoch > settings.epochs - settings.averaged_epochs:
            average.update_parameters(model)
    # The averaged weights give other grids, so batch norm must measure them again.
    # ConvNeXt has no batch norm, so nothing happens there.
    update_bn(((normalize(images.to(device)),) for images, _ in batches), average)
    return average.module, normalize, history


def run_fold(
    settings: CvSettings,
    images: Sequence[torch.Tensor],
    rows: Sequence[SplitRow],
    folds: Sequence[int],
    fold: int,
    device: torch.device,
    output: Path,
) -> dict:
    """Train on four folds, predict the fifth, and save everything about it.

    For tracing, every image holds its outline as the last channel.
    """
    output.mkdir(parents=True, exist_ok=True)  # A stopped fold left its folder. run() guards ours.
    first_map = 3 if settings.has_photo else 0

    def one_side(positions: list[int]) -> tuple[list[torch.Tensor], list[int], list[str]]:
        side = [images[i] for i in positions]
        groups = [rows[i].group for i in positions]
        if settings.dem_mode == "shuffled":
            partners = choose_partners(groups, settings.seed)
            side = swap_terrain(side, partners, first_map)
        return side, [rows[i].label for i in positions], groups

    held_out = [i for i, value in enumerate(folds) if value == fold]
    train_images, train_labels, _ = one_side([i for i, f in enumerate(folds) if f != fold])
    images_out, labels_out, groups_out = one_side(held_out)
    if settings.tracing > 0:
        images_out = [image[:-1] for image in images_out]  # No outlines in validation.

    augment = TrainingAugmentation(
        max_shift=settings.max_shift, color_strength=0.1 if settings.has_photo else 0
    )
    training = Examples(train_images, train_labels, augment)
    validation = Examples(images_out, labels_out)
    model, normalize, history = train_fold(settings, training, validation, device)
    probabilities = predict(model, DataLoader(validation, 64), normalize, device).probabilities
    result = {"fold": fold, "scores": scores_of(labels_out, probabilities)}

    if settings.has_photo and settings.maps and settings.dem_mode == "real":
        # Does the trained model use its terrain? Give it the wrong one. Without a
        # photo this says nothing: the same scores would only change places.
        for name, labels in (("shuffled", None), ("same_class", labels_out)):
            partners = choose_partners(groups_out, settings.seed, labels)
            wrong = Examples(swap_terrain(images_out, partners, first_map), labels_out)
            answers = predict(model, DataLoader(wrong, 64), normalize, device)
            result[f"scores_with_{name}_dem"] = scores_of(labels_out, answers.probabilities)

    with (output / "history.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, history[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    with (output / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("sample_id", "label", "fold", "probability"))
        for i, probability in zip(held_out, probabilities, strict=True):
            writer.writerow((rows[i].sample_id, rows[i].label, fold, probability))
    # The model gets its name last, so a fold with a "model.pt" is always complete.
    unfinished = output / "model.part"
    torch.save({"weights": model.state_dict(), "normalization": asdict(normalize)}, unfinished)
    unfinished.replace(output / "model.pt")
    return result


def check_stopped_run(settings: CvSettings, output: Path, ledger: Path, folds_sha256: str) -> None:
    """Refuse to continue a run that finished, or that used other settings or folds."""
    if settings.has_photo and settings.maps:
        raise ValueError("The scores with the wrong terrain are not saved, so start again")
    if (output / "record.json").exists():
        raise FileExistsError(f"{output} is already finished")
    with ledger.open(newline="") as file:
        lines = [line for line in csv.DictReader(file) if line["name"] == output.name]
    if not lines or lines[-1]["status"] != "failed":
        raise ValueError(f"The ledger has no stopped run '{output.name}'")
    same_settings = json.loads(lines[-1]["settings"]) == json.loads(json.dumps(asdict(settings)))
    if not same_settings or lines[-1]["folds_sha256"] != folds_sha256:
        raise ValueError("The stopped run used other settings or other folds")


def load_fold(output: Path, rows: Sequence[SplitRow], folds: Sequence[int], fold: int) -> dict:
    """Measure a fold again from its saved answers."""
    with (output / "predictions.csv").open(newline="") as file:
        lines = list(csv.DictReader(file))
    expected = [(r.sample_id, r.label) for r, f in zip(rows, folds, strict=True) if f == fold]
    if [(line["sample_id"], int(line["label"])) for line in lines] != expected:
        raise ValueError(f"{output} holds answers for other photos")
    probabilities = [float(line["probability"]) for line in lines]
    return {"fold": fold, "scores": scores_of([label for _, label in expected], probabilities)}


def run(
    settings: CvSettings,
    device: torch.device,
    data_folder: Path,
    split_file: Path,
    fold_file: Path,
    output: Path,
    ledger: Path,
    chosen_folds: Sequence[int] = tuple(range(1, FOLDS + 1)),
    note: str = "",
    resume: bool = False,
) -> dict:
    """Run the chosen folds and add one line to the ledger, also after a failure.

    With resume, a stopped run continues: finished folds stay, the others are trained.
    Every fold starts from the same seed, so the order and the break change nothing.
    """
    if resume:
        check_stopped_run(settings, output, ledger, file_hash(fold_file))
        old = [fold for fold in chosen_folds if (output / f"fold{fold}" / "model.pt").exists()]
        note = f"continued, folds {old} are from before the stop. {note}".strip()
    else:
        output.mkdir(parents=True)  # Stops if the folder exists, so no run is overwritten.
        old = []
    start = time.perf_counter()
    if len(chosen_folds) < FOLDS:
        note = f"only folds {list(chosen_folds)}. {note}".strip()
    line = {
        "name": output.name,
        "settings": asdict(settings),
        "folds_sha256": file_hash(fold_file),
    }
    results = []
    try:
        rows, folds = load_folds(split_file, fold_file)
        pairs = {p.sample_id: p for group in find_pairs(data_folder).values() for p in group}
        with ThreadPoolExecutor() as pool:  # map keeps the original order.
            images = list(pool.map(lambda row: load_image(pairs[row.sample_id], settings), rows))
            if settings.tracing > 0:  # One tensor for both, so memory holds no copies.
                outlines = pool.map(lambda row: load_outline(row, data_folder, IMAGE_SIZE), rows)
                for i, outline in enumerate(outlines):
                    images[i] = torch.cat((images[i], outline))
        for fold in chosen_folds:
            folder = output / f"fold{fold}"
            if fold in old:
                result = load_fold(folder, rows, folds, fold)
            else:
                result = run_fold(settings, images, rows, folds, fold, device, folder)
            results.append(result)
            minutes = (time.perf_counter() - start) / 60
            print(f"fold {fold}  AP {result['scores']['ap']:.4f}  {minutes:.1f} min", flush=True)
    except BaseException as error:  # Also Ctrl+C.
        line["note"] = f"{type(error).__name__}: {error}. {note}".strip()
        line["minutes"] = round((time.perf_counter() - start) / 60, 1)
        line["fold_aps"] = [round(r["scores"]["ap"], 4) for r in results]
        add_line(ledger, status="failed", **line)
        raise

    summary = summarize([r["scores"] for r in results])
    record = {
        "settings": asdict(settings),
        "device": str(device),
        "torch": torch.__version__,
        "summary": summary,
        "folds": results,
    }
    (output / "record.json").write_text(json.dumps(record, indent=2) + "\n")
    add_line(
        ledger,
        status="finished",
        note=note,
        minutes=round((time.perf_counter() - start) / 60, 1),
        fold_aps=[round(r["scores"]["ap"], 4) for r in results],
        ap_mean=round(summary["ap_mean"], 4),
        ap_sd=round(summary["ap_sd"], 4),
        **{
            name: round(summary[f"{name}_mean"], 4)
            for name in ("recall_at_1pct", "recall_at_5pct", "recall_at_10pct")
        },
        **line,
    )
    return record


def run_name(settings: CvSettings) -> str:
    """Name a run after its channels, its DEM mode and every setting that is not the default."""
    changes = [
        f"{name}-{value}"
        for name, value in asdict(settings).items()
        if name not in ("channels", "dem_mode", "seed") and value != getattr(CvSettings, name)
    ]
    channels = "+".join(settings.channels)
    return "_".join([channels, settings.dem_mode, *changes, f"seed{settings.seed}"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and check one design on 5 folds.")
    parser.add_argument("--channels", nargs="+", choices=(PHOTO, *MAP_NAMES), required=True)
    parser.add_argument("--dem-mode", choices=DEM_MODES, default=CvSettings.dem_mode)
    parser.add_argument("--seed", type=int, default=CvSettings.seed)
    parser.add_argument("--epochs", type=int, default=CvSettings.epochs)
    parser.add_argument("--averaged-epochs", type=int, default=CvSettings.averaged_epochs)
    parser.add_argument("--learning-rate", type=float, default=CvSettings.learning_rate)
    parser.add_argument("--dem-blur", type=float, default=CvSettings.dem_blur)
    parser.add_argument("--network", choices=NETWORKS, default=CvSettings.network)
    parser.add_argument("--max-shift", type=float, default=CvSettings.max_shift)
    parser.add_argument("--tracing", type=float, default=CvSettings.tracing)
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(1, FOLDS + 1)))
    parser.add_argument("--note", default="")
    parser.add_argument("--resume", action="store_true", help="continue a stopped run")
    parser.add_argument("--device", choices=DEVICE_NAMES, default="auto")
    parser.add_argument(
        "--data", type=Path, default=Path("data/raw/bijie/Bijie-landslide-dataset")
    )
    parser.add_argument("--split", type=Path, default=Path("splits/split.csv"))
    parser.add_argument("--fold-file", type=Path, default=Path("splits/folds.csv"))
    parser.add_argument("--output", type=Path, help="new folder for the results")
    parser.add_argument("--ledger", type=Path, default=Path("runs/ledger.csv"))
    options = parser.parse_args()

    settings = CvSettings(
        channels=tuple(options.channels),
        dem_mode=options.dem_mode,
        seed=options.seed,
        epochs=options.epochs,
        averaged_epochs=options.averaged_epochs,
        learning_rate=options.learning_rate,
        dem_blur=options.dem_blur,
        network=options.network,
        max_shift=options.max_shift,
        tracing=options.tracing,
    )
    record = run(
        settings,
        choose_device(options.device),
        options.data,
        options.split,
        options.fold_file,
        options.output or Path("runs/cv") / run_name(settings),
        options.ledger,
        options.folds,
        options.note,
        options.resume,
    )
    for name, value in record["summary"].items():
        print(f"  {name:<22}{value:.4f}")


if __name__ == "__main__":
    main()
