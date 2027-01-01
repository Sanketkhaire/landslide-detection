import json

import cv2
import numpy as np
import pytest
import torch

from landslide_detection import predict
from landslide_detection.dataset import ImageLoadError
from landslide_detection.normalization import Normalization
from landslide_detection.pretrained import LandslideConvNeXt
from landslide_detection.train import PrepareInput

NORMALIZATION = {"averages": [120.0, 110.0, 100.0, 90.0], "spreads": [60.0, 50.0, 40.0, 30.0]}


@pytest.fixture(scope="module")
def run_folder(tmp_path_factory):
    """A finished run with random weights, so no download is needed."""
    folder = tmp_path_factory.mktemp("run")
    torch.manual_seed(0)
    torch.save(LandslideConvNeXt(pretrained=False).state_dict(), folder / "weights.pt")
    record = {
        "settings": {"version": "rgb", "network": "convnext"},
        "normalization": NORMALIZATION,
        "validation": {"cutoff": 0.25},
    }
    (folder / "record.json").write_text(json.dumps(record))
    return folder


@pytest.fixture(scope="module")
def model_file(run_folder):
    path = run_folder / "small" / "model.pt"
    predict.export_model(run_folder, path)
    return path


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "photo.png"
    pixels = np.random.default_rng(0).integers(0, 256, (90, 120, 3), dtype=np.uint8)
    cv2.imwrite(str(path), pixels)
    return path


def test_exported_model_gives_the_same_score(run_folder, model_file, photo):
    detector = predict.load_detector(model_file, torch.device("cpu"))

    model = LandslideConvNeXt(pretrained=False)
    model.load_state_dict(torch.load(run_folder / "weights.pt"))
    prepare = PrepareInput(Normalization(*map(tuple, NORMALIZATION.values())), "rgb")
    image = torch.cat([predict.resize(predict.read_photo(photo), 256), torch.ones(1, 256, 256)])
    with torch.no_grad():
        expected = torch.sigmoid(model.eval()(prepare(image.unsqueeze(0)))).item()

    assert detector.score(photo) == pytest.approx(expected, abs=0.001)
    assert detector.cutoff == 0.25


def test_exported_file_is_half_the_size(run_folder, model_file):
    assert model_file.stat().st_size < 0.51 * (run_folder / "weights.pt").stat().st_size


def test_a_model_that_reads_the_dem_is_refused(tmp_path):
    record = {"settings": {"version": "rgb_dem", "network": "convnext"}}
    (tmp_path / "record.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="photo-only"):
        predict.export_model(tmp_path, tmp_path / "model.pt")


def test_photo_is_read_as_red_green_blue(tmp_path):
    path = tmp_path / "red.png"
    cv2.imwrite(str(path), np.full((4, 4, 3), (0, 0, 255), dtype=np.uint8))  # OpenCV: BGR.
    assert predict.read_photo(path)[0, 0].tolist() == [255, 0, 0]


def test_transparent_and_gray_photos_become_three_channels(tmp_path):
    for name, shape in (("transparent.png", (4, 4, 4)), ("gray.png", (4, 4))):
        cv2.imwrite(str(tmp_path / name), np.full(shape, 200, dtype=np.uint8))
        assert predict.read_photo(tmp_path / name).shape == (4, 4, 3)


def test_folder_gives_only_its_photos_in_order(tmp_path):
    for name in ("b.JPG", "a.png", "notes.txt"):
        (tmp_path / name).touch()
    assert [path.name for path in predict.find_photos([tmp_path])] == ["a.png", "b.JPG"]


def test_missing_photo_and_empty_folder_are_errors(tmp_path):
    with pytest.raises(ImageLoadError, match="not found"):
        predict.find_photos([tmp_path / "missing.jpg"])
    with pytest.raises(ImageLoadError, match="no photos"):
        predict.find_photos([tmp_path])


def test_score_at_the_cutoff_means_landslide():
    assert predict.result_line("a", 0.5, 0.5, 5).endswith("  LANDSLIDE")
    assert predict.result_line("a", 0.499, 0.5, 5).endswith("no landslide")


def test_command_prints_every_photo(model_file, photo, capsys):
    predict.main([str(photo), "--model", str(model_file), "--device", "cpu"])
    printed = capsys.readouterr().out
    assert "photo.png" in printed
    assert "of 1\n" in printed
    assert "\033" not in printed  # No color codes in a file or pipe.


def test_unreadable_photo_gives_a_short_message(model_file, tmp_path):
    (tmp_path / "broken.jpg").write_text("not a photo")
    with pytest.raises(SystemExit, match="not a readable photo"):
        predict.main([str(tmp_path), "--model", str(model_file), "--device", "cpu"])


def test_published_model_tells_a_clear_landslide_from_forest():
    detector = predict.load_detector(predict.MODEL_FILE, torch.device("cpu"))
    assert detector.score(predict.EXAMPLES / "landslide_3_west_salt_creek_top.jpg") > 0.98
    assert detector.score(predict.EXAMPLES / "no_landslide_1_forest.jpg") < 0.3


def test_example_photos_are_in_the_repository():
    assert len(predict.find_photos([predict.EXAMPLES])) == 6
