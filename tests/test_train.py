"""Tests for the training loop, using tiny made-up photos."""

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from landslide_detection import train
from landslide_detection.dataset import TERRAIN_FORMS, StoredPhotos, load_pair
from landslide_detection.model import LandslideCNN, SeparateDemCNN
from landslide_detection.normalization import Normalization, measure_normalization
from landslide_detection.pairing import ImagePair
from landslide_detection.pretrained import DEM_STARTS, LandslideConvNeXt
from landslide_detection.split import SplitRow, save_split
from landslide_detection.train import (
    Predictions,
    PrepareInput,
    Settings,
    choose_photos,
    fit,
    learning_rate_at,
    load_part,
    predict,
    run,
    run_name,
    train_one_epoch,
)

CPU = torch.device("cpu")


def keep(images):
    return images


def make_batches(count=12, batch_size=4, shuffle=False) -> DataLoader:
    """Photos of random noise. Landslide photos are a little brighter."""
    generator = torch.Generator().manual_seed(0)
    labels = torch.arange(count).remainder(2).float()
    images = torch.randn(count, 4, 16, 16, generator=generator) + labels.view(-1, 1, 1, 1)
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=shuffle)


def make_model() -> LandslideCNN:
    torch.manual_seed(0)
    return LandslideCNN()


def copy_state(model):
    return {name: value.clone() for name, value in model.state_dict().items()}


@pytest.mark.parametrize(
    ("version", "expected"),
    [("rgb", [1, 1, 1, 0]), ("rgb_dem", [1, 1, 1, 1]), ("dem", [0, 0, 0, 1])],
)
def test_each_version_hides_the_right_channels(version, expected):
    prepare = PrepareInput(Normalization((10.0,) * 4, (5.0,) * 4), version)
    images = torch.full((2, 4, 3, 3), 15.0)  # (15 - 10) / 5 = 1

    result = prepare(images)

    assert result[:, :, 0, 0].tolist() == [expected, expected]
    assert (images == 15).all()


def test_an_epoch_updates_once_per_batch_and_averages_per_photo():
    batches = make_batches(count=6, batch_size=4)  # One batch of 4 and one of 2.
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0)  # Weights stay the same.
    steps = []
    optimizer.register_step_post_hook(lambda *_: steps.append(1))

    loss = train_one_epoch(model, batches, keep, optimizer, CPU)

    expected = 0
    for images, labels in batches:
        batch_loss = torch.nn.functional.binary_cross_entropy_with_logits(model(images), labels)
        expected += batch_loss.item() * len(labels)
    assert len(steps) == 2
    assert loss == pytest.approx(expected / 6)


def test_training_switches_back_to_training_mode():
    model = make_model().eval()  # Validation leaves the model like this.
    before = copy_state(model)

    train_one_epoch(model, make_batches(), keep, torch.optim.SGD(model.parameters(), lr=0), CPU)

    # Batch norm updates its saved averages only in training mode.
    saved_averages = "blocks.0.1.running_mean"
    assert not torch.equal(model.state_dict()[saved_averages], before[saved_averages])


def test_old_gradients_are_cleared_before_each_update():
    batches = make_batches(count=4)
    results = []
    for leftover in (0.0, 100.0):
        model = make_model()
        for weight in model.parameters():
            weight.grad = torch.full_like(weight, leftover)
        train_one_epoch(model, batches, keep, torch.optim.SGD(model.parameters(), lr=0.1), CPU)
        results.append(copy_state(model))

    assert all(torch.equal(results[0][name], results[1][name]) for name in results[0])


def test_training_stops_if_the_loss_is_not_a_number():
    model = make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    with pytest.raises(RuntimeError, match="training loss became nan"):
        train_one_epoch(model, make_batches(), lambda images: images * math.nan, optimizer, CPU)


def test_predicting_does_not_change_the_model():
    model = make_model().train()
    before = copy_state(model)

    predict(model, make_batches(), keep, CPU)

    # This also covers the averages that batch norm saves.
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())


def test_predictions_match_the_model():
    model, batches = make_model(), make_batches(count=6)

    result = predict(model, batches, keep, CPU)

    images, labels = batches.dataset.tensors
    with torch.no_grad():
        scores = model.eval()(images)
    assert result.labels == [0, 1, 0, 1, 0, 1]
    assert result.probabilities == pytest.approx(torch.sigmoid(scores).tolist(), abs=1e-5)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, labels)
    assert result.loss == pytest.approx(loss.item(), abs=1e-5)


def fit_with_planned_scores(monkeypatch, planned, **settings):
    """Run fit, but replace the validation AP of each epoch with a planned one."""
    model = make_model()
    planned_scores = iter(planned)
    monkeypatch.setattr(train, "predict", lambda *_: Predictions([1], [0.5], 0.7))
    monkeypatch.setattr(train, "average_precision", lambda *_: next(planned_scores))
    epochs, weights = [], []

    def after_epoch(result):
        epochs.append(result.epoch)
        weights.append(copy_state(model))

    best = fit(
        model, make_batches(4), make_batches(4), keep, Settings(**settings), CPU, after_epoch
    )
    return best, epochs, weights, model


def test_stops_after_the_patience_runs_out(monkeypatch):
    planned = [0.5, 0.8, 0.7, 0.8, 0.6, 0.9]

    best, epochs, _, _ = fit_with_planned_scores(monkeypatch, planned, patience=3)

    # Epoch 4 only equals the best, so epochs 3, 4 and 5 bring no improvement.
    assert epochs == [1, 2, 3, 4, 5]
    assert (best.epoch, best.validation_ap) == (2, 0.8)


def test_improvement_restarts_the_patience(monkeypatch):
    planned = [0.5, 0.4, 0.6, 0.5, 0.7, 0.6, 0.6]

    best, epochs, _, _ = fit_with_planned_scores(monkeypatch, planned, patience=2)

    assert epochs == [1, 2, 3, 4, 5, 6, 7]
    assert best.epoch == 5


def test_never_runs_longer_than_the_maximum(monkeypatch):
    _, epochs, _, _ = fit_with_planned_scores(monkeypatch, [0.1, 0.2, 0.3, 0.4], max_epochs=3)

    assert epochs == [1, 2, 3]


def test_weights_of_the_best_epoch_are_put_back(monkeypatch):
    _, _, weights, model = fit_with_planned_scores(monkeypatch, [0.5, 0.8, 0.7, 0.6], patience=2)

    final = model.state_dict()
    assert all(torch.equal(final[name], value) for name, value in weights[1].items())
    assert not torch.equal(final["output.weight"], weights[3]["output.weight"])


def test_cosine_schedule_worked_out_by_hand():
    settings = Settings(max_epochs=4, learning_rate=0.001, schedule="cosine")

    rates = [learning_rate_at(epoch, settings) for epoch in (1, 2, 3, 4)]

    # cos of 0, 45, 90 and 135 degrees is 1, 0.7071, 0 and -0.7071.
    assert rates == pytest.approx([0.001, 0.000853553, 0.0005, 0.000146447], rel=1e-5)


def test_constant_schedule_never_changes():
    assert {learning_rate_at(epoch, Settings()) for epoch in range(1, 51)} == {0.001}


def test_unknown_schedule_raises_an_error():
    with pytest.raises(ValueError, match="Unknown schedule"):
        learning_rate_at(1, Settings(schedule="cosin"))


def test_each_epoch_trains_with_its_own_learning_rate(monkeypatch):
    settings = Settings(max_epochs=4, schedule="cosine")
    used, reported = [], []

    def remember(model, batches, prepare, optimizer, device):
        used.append(optimizer.param_groups[0]["lr"])
        return 0.7

    monkeypatch.setattr(train, "train_one_epoch", remember)
    fit(
        make_model(),
        make_batches(4),
        make_batches(4),
        keep,
        settings,
        CPU,
        lambda result: reported.append(result.learning_rate),
    )

    assert used == reported == [learning_rate_at(epoch, settings) for epoch in (1, 2, 3, 4)]


def test_learns_an_easy_difference_between_the_classes():
    model = make_model()
    settings = Settings(max_epochs=15, learning_rate=0.01)

    best = fit(model, make_batches(24, shuffle=True), make_batches(24), keep, settings, CPU)

    result = predict(model, make_batches(24), keep, CPU)
    assert best.validation_ap == 1
    landslides = [p for p, label in zip(result.probabilities, result.labels, strict=True) if label]
    others = [p for p, label in zip(result.probabilities, result.labels, strict=True) if not label]
    assert min(landslides) > max(others)


@pytest.fixture
def fake_project(tmp_path):
    """Ten photos on disk. Two test photos are in the split but do not exist."""
    random = np.random.default_rng(0)
    rows = []
    for i in range(12):
        part = "training" if i < 6 else "validation" if i < 10 else "test"
        name, label = ("landslide", 1) if i % 2 else ("non-landslide", 0)
        rows.append(SplitRow(f"photo{i}", label, f"photo{i}", part))
        for kind, shape in (("image", (20, 20, 3)), ("dem", (10, 10))):
            folder = tmp_path / "data" / name / kind
            folder.mkdir(parents=True, exist_ok=True)
            if part != "test":
                pixels = random.integers(0, 256, shape, dtype=np.uint8)
                assert cv2.imwrite(str(folder / f"photo{i}.png"), pixels)
    save_split(rows, tmp_path / "split.csv")
    return tmp_path


def run_fake(project, name, **settings):
    settings = Settings(max_epochs=2, batch_size=3, **settings)
    return run(settings, CPU, project / "data", project / "split.csv", project / name)


def test_a_run_saves_its_record_history_predictions_and_weights(fake_project):
    record = run_fake(fake_project, "run")

    folder = fake_project / "run"
    saved = json.loads((folder / "record.json").read_text())
    history = list(csv.DictReader((folder / "history.csv").open()))
    rows = list(csv.DictReader((folder / "validation_predictions.csv").open()))
    assert saved["status"] == "finished"
    assert saved["validation"] == record["validation"]
    assert [row["epoch"] for row in history] == ["1", "2"]
    assert float(history[saved["best_epoch"] - 1]["validation_ap"]) == saved["validation"]["ap"]
    assert [row["sample_id"] for row in rows] == ["photo6", "photo7", "photo8", "photo9"]
    assert [row["label"] for row in rows] == ["0", "1", "0", "1"]

    # The saved weights must give the saved predictions.
    model = LandslideCNN()
    model.load_state_dict(torch.load(folder / "weights.pt", weights_only=True))
    _, photos = load_part(fake_project / "data", fake_project / "split.csv", "validation")
    normalize = Normalization(**saved["normalization"])
    result = predict(model, DataLoader(photos, 4), PrepareInput(normalize, "rgb_dem"), CPU)
    assert result.probabilities == pytest.approx([float(row["probability"]) for row in rows])


def test_a_run_uses_the_chosen_number_of_convolutions(fake_project):
    record = run_fake(fake_project, "run", convolutions=2)

    weights = torch.load(fake_project / "run" / "weights.pt", weights_only=True)
    LandslideCNN(2).load_state_dict(weights)  # Raises an error if the layers differ.
    assert record["settings"]["convolutions"] == 2


def test_a_run_uses_the_chosen_dem_path(fake_project):
    record = run_fake(fake_project, "run", dem_path="separate")

    weights = torch.load(fake_project / "run" / "weights.pt", weights_only=True)
    SeparateDemCNN().load_state_dict(weights)  # Raises an error if the layers differ.
    assert record["settings"]["dem_path"] == "separate"


def test_a_run_uses_the_chosen_terrain_for_both_parts(fake_project):
    record = run_fake(fake_project, "run", version="dem", terrain="steepness")

    def load(part):
        _, photos = load_part(
            fake_project / "data", fake_project / "split.csv", part, terrain="steepness"
        )
        return photos

    normalize = measure_normalization(image for image, _ in load("training"))
    assert record["normalization"]["averages"] == pytest.approx(normalize.averages)
    model = LandslideCNN()
    model.load_state_dict(torch.load(fake_project / "run" / "weights.pt", weights_only=True))
    prepare = PrepareInput(normalize, "dem")
    result = predict(model, DataLoader(load("validation"), 4), prepare, CPU)
    rows = csv.DictReader((fake_project / "run" / "validation_predictions.csv").open())
    assert result.probabilities == pytest.approx([float(row["probability"]) for row in rows])
    assert record["settings"]["terrain"] == "steepness"


def test_each_part_is_loaded_with_the_chosen_terrain(fake_project):
    folder = fake_project / "data" / "non-landslide"
    pair = ImagePair("photo0", folder / "image" / "photo0.png", folder / "dem" / "photo0.png")

    for terrain in TERRAIN_FORMS:
        _, photos = load_part(
            fake_project / "data", fake_project / "split.csv", "training", terrain
        )
        assert torch.equal(photos[0][0], load_pair(pair, terrain=terrain))


def test_command_line_options_reach_the_run(monkeypatch):
    received = []

    def remember(settings, device, data, split, output):
        received.append((settings, str(device), output))
        return {"best_epoch": 1, "seconds": 1, "validation": {}}

    monkeypatch.setattr(train, "run", remember)
    options = (
        "--version dem --seed 3 --schedule cosine --convolutions 2 --dem-path separate "
        "--terrain steepness --network convnext --dem-start photo --training-share 0.1 "
        "--learning-rate 0.0001 --max-epochs 4 --device cpu"
    )
    monkeypatch.setattr("sys.argv", ["train", *options.split()])
    train.main()

    expected = Settings(
        version="dem",
        seed=3,
        schedule="cosine",
        convolutions=2,
        dem_path="separate",
        terrain="steepness",
        network="convnext",
        dem_start="photo",
        training_share=0.1,
        learning_rate=0.0001,
        max_epochs=4,
    )
    assert received == [(expected, "cpu", Path("runs") / run_name(expected))]


@pytest.mark.parametrize(
    ("network", "pretrained", "frozen"),
    [
        ("convnext", True, False),
        ("convnext_frozen", True, True),
        ("convnext_random", False, False),
    ],
)
def test_each_network_name_gives_the_right_model(monkeypatch, network, pretrained, frozen):
    monkeypatch.setattr(train, "LandslideConvNeXt", lambda **options: options)

    for start in DEM_STARTS:
        options = train.make_model(Settings(network=network, dem_start=start))
        assert options == {"pretrained": pretrained, "frozen": frozen, "dem_start": start}


def test_our_own_cnn_has_no_dem_start():
    with pytest.raises(ValueError, match="Only ConvNeXt has a DEM start"):
        train.make_model(Settings(dem_start="photo"))


def test_unknown_network_raises_an_error():
    with pytest.raises(ValueError, match="Unknown network 'resnet'"):
        train.make_model(Settings(network="resnet"))


def test_a_convnext_run_uses_imagenet_colors_and_saves_its_weights(fake_project):
    record = run_fake(fake_project, "run", network="convnext_random")

    _, photos = load_part(fake_project / "data", fake_project / "split.csv", "training")
    measured = measure_normalization(image for image, _ in photos)
    averages = record["normalization"]["averages"]
    assert averages[:3] == pytest.approx([123.675, 116.28, 103.53])
    assert averages[3] == pytest.approx(measured.averages[3])
    weights = torch.load(fake_project / "run" / "weights.pt", weights_only=True)
    LandslideConvNeXt(pretrained=False).load_state_dict(weights)


def test_a_smaller_share_keeps_the_landslide_share():
    labels = [1, 0, 0, 0] * 50  # 50 landslides and 150 others.

    chosen = choose_photos(labels, 0.1, seed=0)

    assert sum(labels[i] for i in chosen) == 5
    assert len(chosen) == len(set(chosen)) == 20
    assert chosen == sorted(chosen)


def test_the_seed_decides_which_photos_are_chosen():
    labels = [1, 0, 0, 0] * 50

    assert choose_photos(labels, 0.1, seed=3) == choose_photos(labels, 0.1, seed=3)
    assert choose_photos(labels, 0.1, seed=3) != choose_photos(labels, 0.1, seed=4)
    assert set(choose_photos(labels, 0.05, seed=3)) < set(choose_photos(labels, 0.1, seed=3))


def test_the_full_share_keeps_every_photo_and_a_tiny_one_keeps_both_classes():
    assert choose_photos([0, 1, 0, 1, 0], 1.0, seed=5) == [0, 1, 2, 3, 4]
    tiny = choose_photos([0, 1, 0, 1, 0], 0.01, seed=5)
    assert sorted([0, 1, 0, 1, 0][i] for i in tiny) == [0, 1]


@pytest.mark.parametrize("share", [0, -0.1, 1.1, math.nan])
def test_an_impossible_share_raises_an_error(share):
    with pytest.raises(ValueError, match="training share must be above 0"):
        choose_photos([0, 1], share, seed=0)


@pytest.mark.parametrize("version", ["rgb", "rgb_dem"])
def test_a_run_trains_only_on_the_chosen_photos(fake_project, monkeypatch, version):
    trained_on = []
    original = train.train_one_epoch

    def remember(model, batches, *others):
        trained_on.extend(batches.dataset.images)
        return original(model, batches, *others)

    monkeypatch.setattr(train, "train_one_epoch", remember)
    record = run_fake(fake_project, "run", version=version, training_share=0.34, seed=1)

    rows, photos = load_part(fake_project / "data", fake_project / "split.csv", "training")
    chosen = choose_photos([row.label for row in rows], 0.34, seed=1)
    images = [photos[i][0] for i in chosen]
    assert len(images) == 2  # One of the 3 photos in each class.
    assert len(trained_on) == 4  # The same two photos in both epochs.
    assert all(torch.equal(a, b) for a, b in zip(trained_on, images * 2, strict=True))
    measured = measure_normalization(images)
    assert record["normalization"]["averages"] == pytest.approx(measured.averages)
    saved = list(csv.DictReader((fake_project / "run" / "training_photos.csv").open()))
    assert [row["sample_id"] for row in saved] == [rows[i].sample_id for i in chosen]
    assert [row["label"] for row in saved] == [str(rows[i].label) for i in chosen]
    predictions = (fake_project / "run" / "validation_predictions.csv").read_text()
    assert len(predictions.splitlines()) == 5  # All 4 validation photos are still used.


def test_run_names_show_every_changed_setting():
    assert run_name(Settings()) == "rgb_dem_seed0"
    assert run_name(Settings(dem_path="separate")) == "rgb_dem_dem_path-separate_seed0"
    steep = Settings(version="dem", convolutions=2, terrain="steepness")
    assert run_name(steep) == "dem_convolutions-2_terrain-steepness_seed0"
    changed = Settings(version="rgb", seed=1, convolutions=2, max_epochs=5)
    assert run_name(changed) == "rgb_max_epochs-5_convolutions-2_seed1"
    few = Settings(network="convnext", dem_start="photo", training_share=0.05)
    assert run_name(few) == "rgb_dem_network-convnext_dem_start-photo_training_share-0.05_seed0"


def test_same_seed_repeats_the_run_and_another_seed_does_not(fake_project):
    def history(name, seed):
        run_fake(fake_project, name, seed=seed)
        rows = csv.DictReader((fake_project / name / "history.csv").open())
        return [row["training_loss"] for row in rows]

    first = history("first", 0)

    assert history("again", 0) == first
    assert history("other", 1) != first


def test_training_photos_are_augmented_but_validation_photos_are_not(fake_project, monkeypatch):
    augmented = {}

    def remember(photos, transform=None):
        augmented[len(photos)] = transform is not None
        return StoredPhotos(photos, transform)

    monkeypatch.setattr(train, "StoredPhotos", remember)
    record = run_fake(fake_project, "run")

    assert augmented == {6: True, 4: False}  # 6 training and 4 validation photos.
    _, photos = load_part(fake_project / "data", fake_project / "split.csv", "training")
    unchanged = measure_normalization(image for image, _ in photos)
    assert record["normalization"]["averages"] == pytest.approx(unchanged.averages)


def test_a_run_never_overwrites_another(fake_project):
    (fake_project / "run").mkdir()

    with pytest.raises(FileExistsError):
        run_fake(fake_project, "run")


def test_a_failed_run_keeps_a_record(fake_project, monkeypatch):
    def fail(*_):
        raise RuntimeError("stopped")

    monkeypatch.setattr(train, "fit", fail)
    with pytest.raises(RuntimeError, match="stopped"):
        run_fake(fake_project, "run")

    assert json.loads((fake_project / "run" / "record.json").read_text())["status"] == "started"


def test_the_test_photos_cannot_be_loaded(fake_project):
    with pytest.raises(ValueError, match="must not open the 'test' photos"):
        load_part(fake_project / "data", fake_project / "split.csv", "test")
