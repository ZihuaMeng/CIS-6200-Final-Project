"""Rebuild the main comparisons from published records. No generation or training.

The standard-library path needs no packages. With --bootstrap, NumPy additionally
repeats the fixed question resampling specified in Appendix E.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, stdev

import audit_grading

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SEEDS = (2026121201, 2026121202, 2026121203)
SETS = ("first", "repeat")
METHODS = {
    "old16": "Early 16",
    "new16": "Current 16",
    "new8": "Current 8",
    "hold": "Hold",
    "count_only": "Count",
    "pooled_plus": "Count + gradient",
}
PAIRS = (("old16", "new16"), ("old16", "new8"), ("count_only", "pooled_plus"))


def require(ok, what):
    if not ok:
        raise ValueError(f"Record check failed: {what}")


def near(x, y, what):
    require(math.isclose(x, float(y), rel_tol=0, abs_tol=1e-9), f"{what}: {x} vs {y}")


def rows(filename):
    with (DATA / filename).open(encoding="utf8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_checked(path, sha=None):
    raw = path.read_bytes()
    if sha is not None:
        require(hashlib.sha256(raw).hexdigest() == sha, path)
    return json.loads(raw)


def center(error):
    avg = fmean(error)
    return [x - avg for x in error]


def loss(error, omit=None):
    """Center each error vector on its own questions, then take the mean square."""
    kept = [v for i, v in enumerate(error) if i != omit]
    return fmean(x * x for x in center(kept))


def clip(p):
    return min(1.0, max(0.0, p))


def rebuild(record, q, block):
    """Use stored directional derivatives. Endpoints never enter this function."""
    scale = record["horizon"] / 8
    proj = record["block_projection_past_eight_steps"]
    early, current = ([scale * x for x in proj[t][q]] for t in ("old", "new"))
    k = record["state_wins"][q]
    a = (k + 0.5) / 129
    pair = slice(block, block + 2)
    wins = record["probe_wins16"][q][pair]
    b = (k + sum(wins) + 0.5) / 145
    u = fmean(current[pair])
    other = 2 - block
    v = fmean(current[other : other + 2])
    return {
        "hold": a,
        "old16": clip(a + fmean(early[pair])),
        "new16": clip(a + u),
        "old8": clip(a + early[block]),
        "new8": clip(a + current[block]),
        "blend": clip(a + (early[block] + current[block]) / 2),
        "count_only": b,
        "pooled_plus": clip(b + u),
        "pooled_swap": clip(b + v),
    }


def score_panel(end):
    """Verify hashes, common endpoints, panel order, and unrounded forecasts."""
    horizon = end - 16
    saved = {
        (int(r["seed"]), r["probe_set"], r["question"]): r
        for r in rows("by_item.csv")
        if int(r["end"]) == end
    }
    require(len(saved) == 144, "24 questions x 3 runs x 2 sets")
    labels = []
    errors = {}
    equal = []
    for seed in SEEDS:
        folder = DATA / "locks" / str(seed)
        done = read_checked(folder / f"complete{end}.json")
        commit = read_checked(folder / "commit.json", done["commit_sha"])
        file = f"forecast{horizon}.json"
        f = read_checked(folder / file, commit["forecasts"][file])
        require(
            commit["origin"] == 16
            and not commit["endpoint_answers"]
            and not commit["updates_after_origin"]
            and commit["invariant_weights_rng_and_clean_grads"],
            "origin",
        )
        require(f["origin"] == 16 and f["horizon"] == horizon and f["target"] == end, "horizon")
        require(f["kind"] == "prospective" and commit["unix"] < done["unix"], "record order")
        require(seed == commit["seed"] == done["seed"], "seed")
        if not labels:
            labels = f["question_ids"]
        require(labels == f["question_ids"] and len(set(labels)) == len(labels) == 24, "panel")
        start = read_checked(folder / "state16.json")
        require(start["wins"] == f["state_wins"] and start["ids"] == labels, "start")
        for name, offset in zip(SETS, (0, 2)):
            predictions = [rebuild(f, q, offset) for q in range(24)]
            # Validate every prospective method before reading future outcomes.
            for m, vector in f["predictions"][name].items():
                for j, value in enumerate(vector):
                    near(predictions[j][m], value, m)
            score = read_checked(folder / f"score{end}.json", done["score_sha"])
            endpoint = read_checked(folder / f"state{end}.json")
            require(score["question_ids"] == labels == endpoint["ids"], "endpoint IDs")
            require(
                endpoint["n"] == start["n"] == 128 and score["endpoint_wins"] == endpoint["wins"],
                "endpoint counts",
            )
            y = [n / 128 for n in endpoint["wins"]]
            for j, values in enumerate(predictions):
                ref = saved[seed, name, labels[j]]
                near(y[j], ref["observed"], "endpoint")
                for m, v in values.items():
                    near(v, ref[m], m)
                wins = sum(
                    sum(f[key][j][offset : offset + 2]) for key in ("probe_wins8", "probe_wins16")
                )
                tie = values["hold"] == values["old16"] == values["new16"]
                require(tie == (wins in (0, 32)), "empirical unanimous cases")
                if tie:
                    equal.append((seed, name, j, wins))
            for m in predictions[0]:
                errors.setdefault(m, []).append([100 * (v[m] - t) for v, t in zip(predictions, y)])
    require(
        sum(t[-1] == 32 for t in equal) == 61 and len(equal) == 71, "61 all-pass and 10 all-fail"
    )
    return labels, errors, equal


def intervals(errors):
    """Optional independent implementation of Appendix E (fixed bootstrap seed)."""
    import numpy as np

    indices = np.random.default_rng(2026121209).integers(24, size=(10000, 24))
    result = {}
    for name in METHODS:
        # Paired question draws, including duplicates. All sets use the same indices.
        result[name] = np.mean(
            [np.var(np.asarray(e)[indices], axis=1) for e in errors[name]], axis=0
        )
    return result


def compare(end, bootstrap):
    labels, err, ties = score_panel(end)

    def index(filename, key):
        return {
            r[key]: r for r in rows(filename) if int(r["end"]) == end and r["scope"] == "three"
        }

    means = index("methods_new.csv", "method")
    refs = index("paired_new.csv", "pair")
    draws = intervals(err) if bootstrap else None
    totals = {m: fmean(loss(x) for x in arr) for m, arr in err.items()}
    for m, value in totals.items():
        near(value, means[m]["centered_mse_pp2"], m)
        near(fmean(fmean(i * i for i in x) for x in err[m]), means[m]["raw_mse_pp2"], m)
    print(f"\nTable 1 | {end - 16} steps | centered MSE (pp²)")
    for m, label in METHODS.items():
        print(f"  {label:<19} {totals[m]:7.3f}")
    print("  Paired gaps (positive favors the second method)")
    for a, b in PAIRS:
        pair = a + "_minus_" + b
        ref = refs[pair]
        gap = totals[a] - totals[b]
        near(gap, ref["delta_pp2"], pair)
        lo, hi = float(ref["q025"]), float(ref["q975"])
        if draws is not None:
            import numpy as np

            lower, upper = np.quantile(draws[a] - draws[b], [0.025, 0.975])
            near(lower, lo, pair)
            near(upper, hi, pair)
        # Sets share endpoints. Average their coefficients before squaring.
        norm = 0.0
        for j in (0, 2, 4):
            diff = center(
                [
                    (err[a][j][i] - err[b][j][i] + err[a][j + 1][i] - err[b][j + 1][i]) / 200
                    for i in range(24)
                ]
            )
            norm += sum((v / (3 * 24)) ** 2 for v in diff)
        half = 1e4 * math.sqrt(2 * math.log(40) * norm / 128)
        near(gap + half, ref["endpoint_hi"], "endpoint bound")
        near(gap - half, ref["endpoint_lo"], "endpoint bound")
        omit = {
            r["omitted"]: r
            for r in rows("loo_all.csv")
            if r["scope"] == "three" and int(r["end"]) == end and r["pair"] == pair
        }
        reversals = []
        for i, q in enumerate(labels):
            left = fmean(loss(x, i) - loss(y, i) for x, y in zip(err[a], err[b]))
            near(left, omit[q]["without_pp2"], q)
            if left * gap < 0:
                reversals.append(q.split("_")[-1])
        print(
            f"  {METHODS[a]} − {METHODS[b]}  {gap:+.3f}  [{lo:.3f}, {hi:.3f}]   omission flips: {', '.join(reversals) or 'none'}"
        )
    return ties


def synthetic():
    ref = read_checked(DATA / "contrasts.json")
    metrics = {
        (r["method"], int(r["group"])): float(r["expected_cmse_pp2"])
        for r in rows("group_metrics.csv")
        if r["stratum"] == "sampled"
    }
    print("Figure 2 | Early − Current, paired groups (pp²)")
    for pair, values in ref.items():
        a, b = pair.split("_minus_")
        gaps = [metrics[a, i] - metrics[b, i] for i in range(1, 33)]
        half = 2.0395134463964077 * stdev(gaps) / math.sqrt(32)
        avg = fmean(gaps)
        near(avg, values["mean"], pair)
        near(avg - half, values["lo"], pair)
        near(avg + half, values["hi"], pair)
        wins = sum(x > 0 for x in gaps)
        require(wins == values["positive_groups"], pair)
        print(f"  {pair:<27} {avg:+.3f}  {wins:2d}/32 favor Current")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bootstrap", action="store_true", help="Recreate the saved percentile bounds with NumPy."
    )
    args = parser.parse_args()
    synthetic()
    short = compare(24, args.bootstrap)
    long = compare(48, args.bootstrap)
    require(short == long, "Hold matches at both horizons")
    print("\n71/144 paired cases match Hold at both horizons.")
    print(
        "Question intervals:",
        "recomputed" if args.bootstrap else "archived (use --bootstrap to recompute)",
    )
    audit_grading.main()
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
