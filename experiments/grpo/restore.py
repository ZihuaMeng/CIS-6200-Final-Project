"""Restore a stage ZIP and its matching receipt from a previous Colab session."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import google.colab  # noqa: F401  (requires a hosted Colab runtime)

from prepare_data import DATA_SHA, ROOT


def restore(path):
    match = re.fullmatch(r"(202612120[123])_(early|frozen|step24|step48|partial_\d+)\.zip", path.name)
    if not match:
        raise ValueError(f"Unexpected archive name {path.name}")
    target = ROOT / match[1]
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    receipt = json.loads(path.with_suffix(".receipt.json").read_bytes())
    if (path.name != receipt["name"] or path.stat().st_size != receipt["size"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != receipt["sha256"]):
        raise ValueError(f"Receipt mismatch for {path.name}")

    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as directory, ZipFile(path) as archive:
        for name in archive.namelist():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Unexpected archive path {name}")
        folder = Path(directory) / "seed"
        archive.extractall(folder)
        if str(json.loads((folder / "run.json").read_bytes())["seed"]) != target.name:
            raise ValueError("Wrong seed in archive")
        if hashlib.sha256((folder / "data.json").read_bytes()).hexdigest() != DATA_SHA:
            raise ValueError("Wrong panel in archive")
        folder.rename(target)
    print(f"Restored {path.name} into {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    for archive in parser.parse_args().archives:
        restore(archive)
