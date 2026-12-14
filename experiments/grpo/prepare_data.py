"""Reconstruct the registered 56 GSM8K rows from the two original JSONL files."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import reward


HERE = Path(__file__).resolve().parent
ROOT = Path("/content/cis_final")
DATA_SHA = "bea54d0b717d2a340240c78a96a50fa65842bf9adfe8e6cda91d173a1cf060f3"
TRAIN = ("cis6200-probe-drift-20261201-v1", "TRAIN-32")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def rank_key(qid, salt, stream):
    return digest(f"{salt}\n{stream}\n{qid}".encode())


def test_panel(meta):
    """Repeat the two pilot exclusions and select ranks 1001 to 1024 inclusive."""
    indices = list(range(meta["source_row_counts"]["test"]))
    for salt, stream, drop in (
        ("cis6200-probe-drift-20261201-v1", "HELDOUT-6", 6),
        ("cis6200-trained-refresh-20261201-v1", "SUPPORT-SCREEN-48", 48),
        (meta["selection_salt"], meta["selection_stream"], 1000),
    ):
        indices.sort(key=lambda i: (rank_key(f"gsm8k_test_{i}", salt, stream), i))
        indices = indices[drop:]
    return indices[:24]


def fetch_split(split, panel):
    meta = panel["metadata"]
    url = meta["source_urls"][split]
    with urlopen(url, timeout=90) as response:
        raw = response.read()
    lines = raw.splitlines()
    if (digest(raw) != meta["source_sha256"][split]
            or len(lines) != meta["source_row_counts"][split]):
        raise ValueError(f"GSM8K {split} file differs from revision {meta['revision']}")
    stream = TRAIN if split == "train" else (meta["selection_salt"], meta["selection_stream"])
    rows = []
    for index in panel[split]:
        source = json.loads(lines[index])
        question = source["question"]
        qid = f"gsm8k_{split}_{index}"
        rows.append(dict(
            id=qid, task="gsm8k", source_split=split, source_index=index,
            question=question, answer=source["answer"].rsplit("#### ", 1)[1].strip(),
            prompt=question + meta["prompt_suffix"],
            question_sha256=digest(" ".join(question.split()).encode()),
            selection_sha256=rank_key(qid, *stream),
        ))
    return rows


def load_verified():
    raw = (ROOT / "data.json").read_bytes()
    if digest(raw) != DATA_SHA:
        raise ValueError("Prepared panel does not match the original experiment")
    return json.loads(raw)


def check_scorer(data):
    rows = data["train"] + data["heldout"]
    reward.install(data["units"])
    if reward.check_fixtures(rows, data["units"]) != 336:
        raise ValueError("Unexpected number of grader checks")
    for row in rows:
        altered = Fraction(row["answer"].replace(",", "")) + 1
        if reward.score(row, rf"\boxed{{{altered}}}")["reward"]:
            raise ValueError(f"Wrong answer accepted for {row['id']}")
        correct = rf'\boxed{{{row["answer"]}}}'
        if reward.extract({"id": row["id"]}, correct) != reward.extract(row, correct):
            raise ValueError(f"Extraction depends on reference for {row['id']}")


def main():
    import google.colab  # noqa: F401  (requires a hosted Colab runtime)

    panel = json.loads((HERE / "panel.json").read_bytes())
    if test_panel(panel["metadata"]) != panel["test"]:
        raise ValueError("Held-out ranks changed")
    data = dict(train=fetch_split("train", panel), heldout=fetch_split("test", panel),
                units=panel["units"], metadata=panel["metadata"])
    raw = (json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    if digest(raw) != DATA_SHA:
        raise ValueError("Reconstructed input differs from the original data.json")
    check_scorer(data)
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "data.json"
    if path.exists():
        load_verified()
    else:
        path.write_bytes(raw)
    print(f"Verified 32 train and 24 test rows. SHA-256 {DATA_SHA}")


if __name__ == "__main__":
    main()
