"""Score photos with the trained model, from the command line.

    uv run landslide                     the example photos in this repository
    uv run landslide photo.jpg folder/   your own photos

The trained model is in models/. It works best on a view from straight above, about 200 m wide.
"""

import argparse
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import torch
from torch import nn

from landslide_detection.dataset import IMAGE_SIZE, ImageLoadError, resize
from landslide_detection.device import DEVICE_NAMES, choose_device
from landslide_detection.normalization import Normalization
from landslide_detection.pretrained import LandslideConvNeXt
from landslide_detection.train import PrepareInput

PROJECT = Path(__file__).parents[2]
EXAMPLES = PROJECT / "examples"
MODEL_FILE = PROJECT / "models" / "landslide_convnext_tiny.pt"
PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")
BAR_LENGTH = 20
RED, GREEN, GRAY = 31, 32, 90  # Terminal color codes.


@dataclass(frozen=True)
class Detector:
    """A trained model with everything it needs to score a photo."""

    model: nn.Module
    prepare: PrepareInput
    cutoff: float  # A score from this value up means "landslide".
    device: torch.device

    @torch.no_grad()  # No gradients, because nothing is learned here.
    def score(self, path: Path) -> float:
        """Return a score between 0 (no landslide) and 1 (landslide)."""
        photo = resize(read_photo(path), IMAGE_SIZE)
        # The network has a DEM channel. This model was trained with zeros there.
        image = torch.cat([photo, torch.zeros(1, IMAGE_SIZE, IMAGE_SIZE)])
        batch = image.unsqueeze(0).to(self.device)
        return torch.sigmoid(self.model(self.prepare(batch))).item()


def read_photo(path: Path):
    """Read any common photo as 8-bit red, green and blue. Transparency is dropped."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ImageLoadError(f"{path}: not a readable photo")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def find_photos(paths: Sequence[Path]) -> list[Path]:
    """List the given photos, and all photos directly inside the given folders."""
    photos = []
    for path in paths:
        if path.is_dir():
            inside = sorted(p for p in path.iterdir() if p.suffix.lower() in PHOTO_TYPES)
            if not inside:
                raise ImageLoadError(f"{path}: no photos in this folder")
            photos += inside
        elif path.is_file():
            photos.append(path)
        else:
            raise ImageLoadError(f"{path}: file not found")
    return photos


def export_model(run_folder: Path, path: Path) -> None:
    """Put the weights, color numbers and cutoff of a finished run in one small file.

    16-bit numbers need half the space of the 32-bit numbers used in training.
    """
    record = json.loads((run_folder / "record.json").read_text())
    settings = record["settings"]
    if (settings["version"], settings["network"]) != ("rgb", "convnext"):
        raise ValueError("Only a photo-only, fine-tuned ConvNeXt can be exported")
    weights = torch.load(run_folder / "weights.pt", map_location="cpu")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "weights": {name: value.half() for name, value in weights.items()},
            "normalization": {
                name: list(values) for name, values in record["normalization"].items()
            },
            "cutoff": record["validation"]["cutoff"],
        },
        path,
    )


def load_detector(path: Path, device: torch.device) -> Detector:
    """Load a file made by export_model."""
    # weights_only refuses files that try to run code.
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = LandslideConvNeXt(pretrained=False)
    model.load_state_dict(saved["weights"])  # Becomes 32-bit again.
    numbers = saved["normalization"]
    normalize = Normalization(tuple(numbers["averages"]), tuple(numbers["spreads"]))
    return Detector(
        model.to(device).eval(), PrepareInput(normalize, "rgb"), saved["cutoff"], device
    )


def paint(text: str, color: int) -> str:
    """Color the text, but only when a person reads it in a terminal."""
    if not sys.stdout.isatty() or "NO_COLOR" in os.environ:
        return text
    return f"\033[{color}m{text}\033[0m"


def result_line(name: str, score: float, cutoff: float, width: int) -> str:
    """Draw one result: name, bar, score and answer."""
    found = score >= cutoff
    filled = round(score * BAR_LENGTH)
    color = RED if found else GREEN
    bar = paint("█" * filled, color) + paint("░" * (BAR_LENGTH - filled), GRAY)
    answer = paint("LANDSLIDE" if found else "no landslide", color)
    return f"  {name:<{width}}  {bar}  {score:.3f}  {answer}"


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="landslide", description="Tell whether satellite or aerial photos show a landslide."
    )
    parser.add_argument(
        "photos", type=Path, nargs="*", help="photos or folders (default: the example photos)"
    )
    parser.add_argument("--device", choices=DEVICE_NAMES, default="auto")
    parser.add_argument("--model", type=Path, default=MODEL_FILE, help="trained model file")
    options = parser.parse_args(arguments)

    try:
        photos = find_photos(options.photos or [EXAMPLES])
        detector = load_detector(options.model, choose_device(options.device))
        width = max(len(photo.name) for photo in photos)
        print(f"\n  Device {detector.device}, landslide from score {detector.cutoff:.3f}\n")
        found = 0
        for photo in photos:
            score = detector.score(photo)
            found += score >= detector.cutoff
            print(result_line(photo.name, score, detector.cutoff, width), flush=True)
        print(f"\n  Photos with a landslide: {found} of {len(photos)}")
        print("  A study project: do not use it for safety decisions.\n")
    except (ImageLoadError, FileNotFoundError, RuntimeError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
