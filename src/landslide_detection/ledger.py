"""One line for every experiment, also for the failed ones.

Lines are only added, never changed, so a bad result cannot disappear.
"""

import csv
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

COLUMNS = (
    "finished",
    "name",
    "status",  # finished or failed
    "ap_mean",
    "ap_sd",
    "fold_aps",
    "recall_at_1pct",
    "recall_at_5pct",
    "recall_at_10pct",
    "minutes",
    "settings",
    "commit",
    "code_sha256",  # Tells apart versions of the code that were not committed.
    "folds_sha256",
    "note",
)


def add_line(path: Path, **values) -> None:
    """Add one experiment. Lists and settings are stored as JSON."""
    unknown = set(values) - set(COLUMNS)
    if unknown:
        raise ValueError(f"The ledger has no columns {sorted(unknown)}")
    line = {
        "finished": datetime.now().isoformat(timespec="seconds"),
        "commit": commit(),
        "code_sha256": code_hash(),
        **values,
    }
    line = {
        name: json.dumps(value) if isinstance(value, (dict, list, tuple)) else value
        for name, value in line.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(line)


def commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def code_hash() -> str:
    """Return one fingerprint for all source files of this package."""
    fingerprint = hashlib.sha256()
    for file in sorted(Path(__file__).parent.glob("*.py")):
        fingerprint.update(file.name.encode() + file.read_bytes())
    return fingerprint.hexdigest()
