"""Tests for the experiment ledger."""

import csv
import json

import pytest

from landslide_detection.ledger import add_line


def test_lines_are_added_below_the_old_ones(tmp_path):
    path = tmp_path / "new" / "ledger.csv"
    add_line(path, name="first", status="finished", fold_aps=[0.5, 0.6], settings={"seed": 1})
    before = path.read_text()
    add_line(path, name="second", status="failed", note='stopped, "early"')

    assert path.read_text().startswith(before)
    first, second = csv.DictReader(path.open(newline=""))
    assert json.loads(first["fold_aps"]) == [0.5, 0.6]
    assert json.loads(first["settings"]) == {"seed": 1}
    assert len(first["code_sha256"]) == 64 and first["commit"] and first["finished"]
    assert (second["status"], second["note"], second["ap_mean"]) == (
        "failed",
        'stopped, "early"',
        "",
    )


def test_an_unknown_column_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="accuracy"):
        add_line(tmp_path / "ledger.csv", name="x", accuracy=0.9)
    assert not (tmp_path / "ledger.csv").exists()
