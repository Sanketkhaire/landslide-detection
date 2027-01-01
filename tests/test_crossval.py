"""Tests for the 5-fold runner, using tiny made-up photos."""

import csv
import json

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from landslide_detection import crossval
from landslide_detection.crossval import (
    CvSettings,
    Examples,
    choose_partners,
    load_image,
    run,
    run_name,
    scores_of,
    summarize,
    swap_terrain,
    train_fold,
)
from landslide_detection.folds import development_rows, make_folds, save_folds
from landslide_detection.model import LandslideCNN
from landslide_detection.pairing import ImagePair
from landslide_detection.split import SplitRow, save_split
from landslide_detection.terrain import MAP_NAMES, terrain_maps
from landslide_detection.tracing import TracingConvNeXt
from landslide_detection.train import predict
from landslide_detection.transforms import TrainingAugmentation

CPU = torch.device("cpu")


@pytest.fixture
def small(monkeypatch):
    """Use small photos and maps, so the tests stay fast."""
    monkeypatch.setattr(crossval, "IMAGE_SIZE", 32)

    def small_maps(dem, blur):
        return torch.nn.functional.avg_pool2d(terrain_maps(dem, blur), 4)

    monkeypatch.setattr(crossval, "terrain_maps", small_maps)


@pytest.fixture
def data(tmp_path):
    """24 development and 4 test photos. The test files are not readable images."""
    generator = np.random.default_rng(0)
    rows = []
    for i in range(28):
        label, test = i % 2, i >= 24
        sample_id = f"{'df' if label else 'no'}{i:03}"
        part = "test" if test else ("training", "validation")[i % 3 == 0]
        rows.append(SplitRow(sample_id, label, sample_id, part))
        for kind, shape in (("image", (40, 44, 3)), ("dem", (20, 22))):
            folder = tmp_path / "data" / ("landslide" if label else "non-landslide") / kind
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{sample_id}.png"
            if test:
                path.write_text("closed")
            else:
                cv2.imwrite(str(path), generator.integers(0, 256, shape, dtype=np.uint8))
    save_split(rows, tmp_path / "split.csv")
    development = development_rows(rows)
    save_folds(development, make_folds(development), tmp_path / "folds.csv")
    return tmp_path


def do_run(data, name="run", resume=False, **changes):
    options = {"channels": ("slope", "curvature"), "epochs": 2, "averaged_epochs": 2} | changes
    settings = CvSettings(**options)
    paths = [data / part for part in ("data", "split.csv", "folds.csv", name, "ledger.csv")]
    return run(settings, CPU, *paths, resume=resume)


def ledger_lines(data):
    return list(csv.DictReader((data / "ledger.csv").open(newline="")))


@pytest.mark.parametrize(
    "wrong",
    [
        {"channels": ("hillshade",)},
        {"channels": ("slope", "slope")},
        {"channels": ("slope",), "dem_mode": "none"},
        {"channels": ("slope",), "dem_mode": "random"},
        {"channels": ()},
        {"channels": ("slope",), "epochs": 5, "averaged_epochs": 6},
        {"channels": ("slope",), "averaged_epochs": 0},
        {"channels": ("photo",), "network": "resnet"},
        {"channels": ("slope",), "network": "convnext"},
        {"channels": ("photo", "slope"), "network": "convnext"},
        {"channels": ("photo",), "tracing": 0.25},
        {"channels": ("photo",), "network": "convnext", "tracing": -1},
    ],
)
def test_impossible_settings_are_refused(wrong):
    with pytest.raises(ValueError):
        CvSettings(**wrong)


def test_channels_are_stacked_in_the_chosen_order(tmp_path):
    generator = np.random.default_rng(0)
    dem = generator.integers(0, 256, (30, 30), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "dem.png"), dem)
    cv2.imwrite(str(tmp_path / "rgb.png"), np.full((60, 60, 3), (30, 20, 10), np.uint8))  # B, G, R
    pair = ImagePair("x", tmp_path / "rgb.png", tmp_path / "dem.png")
    maps = terrain_maps(dem)

    only_maps = load_image(pair, CvSettings(channels=("tpi_large", "slope")))
    assert torch.equal(only_maps, maps[[MAP_NAMES.index("tpi_large"), MAP_NAMES.index("slope")]])

    both = load_image(pair, CvSettings(channels=("photo", "slope")))
    assert both.shape == (4, 256, 256)
    assert both[:3, 100, 100].tolist() == [10, 20, 30]
    assert both[3].mean() == pytest.approx(float(maps[1].mean()), rel=0.01)

    without = load_image(pair, CvSettings(channels=("photo", "slope"), dem_mode="none"))
    assert torch.equal(without, both[:3])

    sharp = load_image(pair, CvSettings(channels=("slope",), dem_blur=0))
    assert torch.equal(sharp[0], terrain_maps(dem, blur=0)[1])


def test_partners_are_used_once_and_never_overlap():
    groups = [f"g{i // 2}" for i in range(40)]
    labels = [int(i < 12) for i in range(40)]

    partners = choose_partners(groups, seed=0)
    assert sorted(partners) == list(range(40))
    assert all(groups[a] != groups[b] for a, b in enumerate(partners))
    assert any(labels[a] != labels[b] for a, b in enumerate(partners))
    assert partners == choose_partners(groups, seed=0) != choose_partners(groups, seed=1)

    same_class = choose_partners(groups, seed=0, labels=labels)
    assert sorted(same_class) == list(range(40))
    assert all(groups[a] != groups[b] for a, b in enumerate(same_class))
    assert all(labels[a] == labels[b] for a, b in enumerate(same_class))

    with pytest.raises(ValueError, match="partner"):
        choose_partners(["same", "same"], seed=0)


def test_only_the_terrain_is_swapped():
    images = [torch.full((5, 2, 2), float(i)) for i in range(3)]
    swapped = swap_terrain(images, [1, 2, 0], first_map=3)
    assert [image[:, 0, 0].tolist() for image in swapped] == [
        [0, 0, 0, 1, 1],
        [1, 1, 1, 2, 2],
        [2, 2, 2, 0, 0],
    ]
    assert images[0].unique().tolist() == [0]


def test_scores_and_summary():
    first = scores_of([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1])
    assert first["ap"] == pytest.approx((1 + 2 / 3) / 2)
    assert first["recall_at_5pct"] == 0.5
    summary = summarize([first, {**first, "ap": first["ap"] - 0.2}])
    assert summary["ap_mean"] == pytest.approx(first["ap"] - 0.1)
    assert summary["ap_sd"] == pytest.approx(0.2 / 2**0.5)
    assert summary["recall_at_10pct_mean"] == 0.5


def make_examples(count=12, brighter=1.0):
    generator = torch.Generator().manual_seed(0)
    labels = [i % 2 for i in range(count)]
    images = [torch.randn(2, 16, 16, generator=generator) + brighter * label for label in labels]
    return Examples(images, labels)


def test_the_final_model_is_the_average_of_the_last_epochs(monkeypatch):
    """Follow the weights after each epoch and average them by hand."""
    seen = []

    def remember(model, batches, prepare, optimizer, device):
        loss = real(model, batches, prepare, optimizer, device)
        seen.append([value.detach().clone() for value in model.parameters()])
        return loss

    real = crossval.train_one_epoch
    monkeypatch.setattr(crossval, "train_one_epoch", remember)
    examples = make_examples()
    settings = CvSettings(channels=("slope", "curvature"), epochs=5, averaged_epochs=3, batch_size=4)

    model, normalize, history = train_fold(settings, examples, make_examples(6), CPU)

    assert len(seen) == len(history) == 5
    for final, *last in zip(model.parameters(), *seen[2:], strict=True):
        torch.testing.assert_close(final, sum(last) / 3)
    # Batch norm belongs to the averaged weights: the first one measures the first
    # convolution, so its average must fit the grids that this model makes now.
    convolution, batch_norm = model.blocks[0][0], model.blocks[0][1]
    grids = convolution(normalize(torch.stack(examples.images)))
    torch.testing.assert_close(
        batch_norm.running_mean, grids.mean(dim=(0, 2, 3)), atol=1e-4, rtol=1e-3
    )


def test_the_validation_photos_cannot_change_the_model():
    settings = CvSettings(channels=("slope", "curvature"), epochs=3, averaged_epochs=2)
    one, _, _ = train_fold(settings, make_examples(), make_examples(6), CPU)
    other, _, _ = train_fold(settings, make_examples(), make_examples(8, brighter=-5), CPU)
    for a, b in zip(one.state_dict().values(), other.state_dict().values(), strict=True):
        assert torch.equal(a, b)


def test_a_full_run_predicts_every_development_photo_once(small, data):
    record = do_run(data)

    predictions = []
    for fold in range(1, 6):
        folder = data / "run" / f"fold{fold}"
        lines = list(csv.DictReader((folder / "predictions.csv").open(newline="")))
        predictions += [(line["sample_id"], line["fold"]) for line in lines]
        assert record["folds"][fold - 1]["scores"] == scores_of(
            [int(line["label"]) for line in lines], [float(line["probability"]) for line in lines]
        )
        assert len(list(csv.DictReader((folder / "history.csv").open(newline="")))) == 2
    with (data / "folds.csv").open(newline="") as file:
        expected = [(row["sample_id"], row["fold"]) for row in csv.DictReader(file)]
    assert sorted(predictions) == sorted(expected)

    (line,) = ledger_lines(data)
    assert line["status"] == "finished" and line["name"] == "run"
    assert json.loads(line["fold_aps"]) == [round(f["scores"]["ap"], 4) for f in record["folds"]]
    assert float(line["ap_mean"]) == round(record["summary"]["ap_mean"], 4)
    assert json.loads(line["settings"])["channels"] == ["slope", "curvature"]
    assert not any("dem" in name for name in record["folds"][0])

    with pytest.raises(FileExistsError):
        do_run(data)


def test_saved_model_gives_the_saved_answers(small, data):
    do_run(data)
    saved = torch.load(data / "run" / "fold1" / "model.pt")
    model = LandslideCNN(2, channels=2)
    model.load_state_dict(saved["weights"])
    normalize = crossval.Normalization(**saved["normalization"])
    line = next(csv.DictReader((data / "run" / "fold1" / "predictions.csv").open(newline="")))
    folder = data / "data" / ("landslide" if line["label"] == "1" else "non-landslide")
    pair = ImagePair("x", folder / "image", folder / "dem" / f"{line['sample_id']}.png")
    examples = Examples([load_image(pair, CvSettings(channels=("slope", "curvature")))], [0])

    answer = predict(model, DataLoader(examples), normalize, CPU)

    assert answer.probabilities[0] == pytest.approx(float(line["probability"]), rel=1e-4)


def test_shuffling_stays_on_one_side_of_the_fold(small, data, monkeypatch):
    """Mark every DEM with its fold and follow the marks into training."""
    seen = []

    def look(settings, training, validation, device):
        for examples in (training, validation):
            seen.append({(int(i[0, 0, 0]), int(i[3, 0, 0])) for i in examples.images})
        raise KeyboardInterrupt

    monkeypatch.setattr(crossval, "train_fold", look)
    monkeypatch.setattr(
        crossval,
        "load_image",
        lambda pair, settings: torch.full((4, 32, 32), float(pair.sample_id[-3:])),
    )
    with pytest.raises(KeyboardInterrupt):
        do_run(data, channels=("photo", "slope"), dem_mode="shuffled")

    with (data / "folds.csv").open(newline="") as file:
        fold_1 = {int(r["sample_id"][-3:]) for r in csv.DictReader(file) if r["fold"] == "1"}
    training, validation = seen
    assert {photo for photo, _ in validation} == {dem for _, dem in validation} == fold_1
    assert {photo for photo, _ in training} == {dem for _, dem in training}
    assert fold_1.isdisjoint(photo for photo, _ in training)
    assert all(photo != dem for photo, dem in training | validation)
    # A stopped run is in the ledger too.
    (line,) = ledger_lines(data)
    assert line["status"] == "failed" and "KeyboardInterrupt" in line["note"]


def test_a_photo_model_is_also_checked_with_the_wrong_terrain(small, data):
    record = do_run(data, channels=("photo", "slope"), epochs=1, averaged_epochs=1)
    assert set(record["folds"][0]) == {
        "fold",
        "scores",
        "scores_with_shuffled_dem",
        "scores_with_same_class_dem",
    }
    shuffled = do_run(
        data, "other", channels=("photo", "slope"), dem_mode="shuffled", epochs=1, averaged_epochs=1
    )
    assert set(shuffled["folds"][0]) == {"fold", "scores"}


def test_terrain_only_training_changes_no_values(small, data, monkeypatch):
    """Color changes would cut off the values below 0."""
    used = []
    monkeypatch.setattr(
        crossval,
        "TrainingAugmentation",
        lambda **options: used.append(options) or TrainingAugmentation(**options),
    )
    do_run(data, epochs=1, averaged_epochs=1)
    do_run(data, "other", channels=("photo", "slope"), epochs=1, averaged_epochs=1)
    assert [u["color_strength"] for u in used] == [0] * 5 + [0.1] * 5

    image = torch.linspace(-50, 300, 4 * 64).view(4, 8, 8)
    changed = TrainingAugmentation(max_shift=0, color_strength=0)(image)
    assert torch.equal(changed.flatten().sort().values, image.flatten().sort().values)


def test_run_name_shows_only_the_changes():
    assert run_name(CvSettings(channels=("height",))) == "height_real_seed0"
    settings = CvSettings(channels=("slope", "curvature"), dem_mode="shuffled", seed=3, dem_blur=0)
    assert run_name(settings) == "slope+curvature_shuffled_dem_blur-0_seed3"


def test_the_seed_decides_the_result():
    def weights(seed):
        settings = CvSettings(("slope", "curvature"), seed=seed, epochs=1, averaged_epochs=1)
        model, _, _ = train_fold(settings, make_examples(), make_examples(6), CPU)
        return model.output.weight

    assert torch.equal(weights(0), weights(0))
    assert not torch.equal(weights(0), weights(1))


@pytest.fixture
def tracing_data(data, monkeypatch):
    """Photos with a bright square as landslide, its outline, and a random ConvNeXt."""
    monkeypatch.setattr(crossval, "IMAGE_SIZE", 64)
    monkeypatch.setattr(crossval, "TracingConvNeXt", lambda: TracingConvNeXt(pretrained=False))
    folder = data / "data" / "landslide"
    (folder / "mask").mkdir()
    for path in (folder / "image").glob("*.png"):
        if path.read_bytes() == b"closed":
            continue
        outline = np.zeros((74, 74), np.uint8)
        outline[15:35, 40:60] = 255
        photo = np.where(outline[:, :, None] > 0, 200, 50).astype(np.uint8).repeat(3, axis=2)
        cv2.imwrite(str(path), photo)
        cv2.imwrite(str(folder / "mask" / path.name), outline)
    return data


TRACING = {
    "channels": ("photo",),
    "network": "convnext",
    "epochs": 1,
    "averaged_epochs": 1,
    "max_shift": 0.25,
    "tracing": 0.25,
}


def test_outlines_move_with_their_photos_and_stay_out_of_validation(tracing_data, monkeypatch):
    seen = []

    def look(settings, training, validation, device):
        seen.append(([training[i] for i in range(len(training))], validation))
        raise KeyboardInterrupt

    monkeypatch.setattr(crossval, "train_fold", look)
    with pytest.raises(KeyboardInterrupt):
        do_run(tracing_data, **TRACING)

    ((training, validation),) = seen
    assert all(len(validation[i][0]) == 3 for i in range(len(validation)))
    places = set()
    for image, label in training:
        assert len(image) == 4
        outline = image[3]
        if label == 0:
            assert outline.max() == 0
            continue
        bright = image[0] > image[0].min() + 0.5 * (image[0].max() - image[0].min())
        assert outline.max() > 0.99 and torch.equal(bright, outline > 0.5)
        places.add(int(outline.argmax()))
    assert len(places) > 5  # Really moved, and each photo in its own way.


def test_a_full_tracing_run(tracing_data, monkeypatch):
    weights = []

    def remember(*arguments):
        weights.append(arguments[-1])
        return real(*arguments)

    real = crossval.train_one_tracing_epoch
    monkeypatch.setattr(crossval, "train_one_tracing_epoch", remember)
    record = do_run(tracing_data, **TRACING)
    assert len(record["folds"]) == 5 and weights == [0.25] * 5
    saved = torch.load(tracing_data / "run" / "fold1" / "model.pt")
    # The numbers that the ImageNet weights expect, on our 0 to 255 scale.
    assert saved["normalization"]["averages"] == pytest.approx((123.675, 116.28, 103.53))
    assert saved["normalization"]["spreads"] == pytest.approx((58.395, 57.12, 57.375))
    history = next(csv.DictReader((tracing_data / "run" / "fold1" / "history.csv").open()))
    assert float(history["tracing_loss"]) > 0 and float(history["training_loss"]) > 0
    plain = do_run(tracing_data, "plain", **{**TRACING, "tracing": 0.0})
    assert plain["settings"]["tracing"] == 0 and len(weights) == 5


def test_a_missing_outline_stops_the_run(tracing_data):
    next((tracing_data / "data" / "landslide" / "mask").glob("*.png")).unlink()
    with pytest.raises(ValueError, match="outline"):
        do_run(tracing_data, **TRACING)
    assert ledger_lines(tracing_data)[0]["status"] == "failed"


def test_the_shift_setting_is_used(small, data, monkeypatch):
    used = []

    def remember(**options):
        used.append(options["max_shift"])
        return TrainingAugmentation(**options)

    monkeypatch.setattr(crossval, "TrainingAugmentation", remember)
    do_run(data, epochs=1, averaged_epochs=1, max_shift=0.2)
    assert used == [0.2] * 5


def stop_in_fold_3(data, monkeypatch, **changes):
    """Start a run and press Ctrl+C in fold 3."""
    calls = []

    def stop(*arguments):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*arguments)

    real = crossval.train_fold
    with monkeypatch.context() as patch:
        patch.setattr(crossval, "train_fold", stop)
        with pytest.raises(KeyboardInterrupt):
            do_run(data, **changes)


def test_a_continued_run_equals_a_run_without_a_stop(small, data, monkeypatch):
    stop_in_fold_3(data, monkeypatch)
    before = (data / "run" / "fold1" / "model.pt").stat().st_mtime_ns
    (data / "run" / "fold3" / "model.part").write_text("half a file")
    trained = []

    def count(*arguments):
        trained.append(1)
        return real(*arguments)

    real = crossval.train_fold
    monkeypatch.setattr(crossval, "train_fold", count)
    continued = do_run(data, resume=True)
    assert len(trained) == 3
    assert (data / "run" / "fold1" / "model.pt").stat().st_mtime_ns == before
    whole = do_run(data, "whole")

    assert continued["folds"] == whole["folds"] and continued["summary"] == whole["summary"]
    for fold in range(1, 6):
        one, other = (data / name / f"fold{fold}" for name in ("run", "whole"))
        assert (one / "predictions.csv").read_text() == (other / "predictions.csv").read_text()
        assert not (one / "model.part").exists()
    stopped, finished, _ = ledger_lines(data)
    assert stopped["status"] == "failed" and len(json.loads(stopped["fold_aps"])) == 2
    assert finished["status"] == "finished" and len(json.loads(finished["fold_aps"])) == 5
    assert "folds [1, 2] are from before the stop" in finished["note"]


def test_only_the_same_stopped_run_can_continue(small, data, monkeypatch):
    with pytest.raises((ValueError, FileNotFoundError)):
        do_run(data, resume=True)  # Nothing to continue.
    stop_in_fold_3(data, monkeypatch)
    with pytest.raises(FileExistsError):
        do_run(data)  # Without the option, the folder stays protected.
    with pytest.raises(ValueError, match="other settings"):
        do_run(data, resume=True, epochs=3)
    with pytest.raises(ValueError, match="no stopped run"):
        do_run(data, "other", resume=True)
    with pytest.raises(ValueError, match="wrong terrain"):
        do_run(data, resume=True, channels=("photo", "slope"))

    fold_file = data / "folds.csv"
    original = fold_file.read_text()
    fold_file.write_text(original + "\n")
    with pytest.raises(ValueError, match="other folds"):
        do_run(data, resume=True)
    fold_file.write_text(original)

    answers = data / "run" / "fold1" / "predictions.csv"
    saved = answers.read_text()
    answers.write_text("\n".join(saved.splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="other photos"):
        do_run(data, resume=True)
    answers.write_text(saved)

    do_run(data, resume=True)
    with pytest.raises(FileExistsError, match="already finished"):
        do_run(data, resume=True)
    (data / "run" / "record.json").unlink()  # The ledger still knows that it finished.
    with pytest.raises(ValueError, match="no stopped run"):
        do_run(data, resume=True)
