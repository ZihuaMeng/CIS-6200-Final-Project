"""Exact Appendix D replay of binary forecasts from step 75 to step 100."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import tempfile
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

ARCHIVE_SHA = "9ef689a41d5db06b4554f5e774db56a4cdf5d681e2031d9b68d16865d04ed733"
SOURCE = Path(__file__).resolve()
DATA = SOURCE.parents[2] / "data"
METRICS = ("expected_cmse_pp2", "root_expected_cmse_pp", "expected_mse_pp2",
           "mean_forecast_cmse_pp2", "centered_probe_variance_pp2", "clip_probability")
BUDGET = ("hold", "old_exact", "new_exact", "old16", "new16", "new8")
GRADIENTS = ("old_exact", "new_exact", "old8", "new8", "old16", "new16", "blend")
METHODS = ("hold", "kernel_old", "kernel_new", *GRADIENTS,
           *("hindsight_" + name for name in GRADIENTS))
COMPONENTS = {"loss_of_mean_pp2": "mean_forecast_cmse_pp2",
              "probe_variance_pp2": "centered_probe_variance_pp2",
              "expected_loss_pp2": "expected_cmse_pp2"}
T31 = 2.0395134463964077
Q = 24
K = np.arange(9)
COUNTS = np.array([math.comb(8, int(k)) for k in K])
COEFF = K * (8 - K) / 56.0
ANCHORS = {"mean": (0.7825829680758877, 0.26229099422782215),
           "sampled": (1.1980996890391022, 0.9046169386683885)}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def close(a, b, reason, tol=1e-11):
    if not np.allclose(a, b, rtol=0, atol=tol):
        raise ValueError(reason)


def read_state(read, step):
    state = read(f"state_{step:03d}.json")
    require(state["step"] == step, "Incorrect snapshot")
    p, z, jac, theta = [np.asarray(state[name], dtype=float)
                        for name in ("p", "z", "jacobian", "theta")]
    require(p.shape == z.shape == (Q,) and jac.shape == (Q, 241)
            and theta.shape == (241,), "Snapshot shape")
    require(all(np.isfinite(x).all() for x in (p, z, jac, theta)), "Nonfinite state")
    close(1 / (1 + np.exp(-z)), p, "Incorrect sigmoid")
    close(jac @ jac.T, state["kernel"], "Incorrect gradient Gram matrix")
    return p, jac, theta


def block(p, directional_logit):
    """Each row contains all nine possible changes and their probabilities."""
    prob = p[:, None]
    mass = COUNTS * prob**K * (1 - prob)**(8 - K)
    changes = directional_logit[:, None] * COEFF
    close(mass.sum(axis=1), 1, "Binomial normalization")
    close(mass @ COEFF, p * (1 - p), "Probe expectation")
    return changes, mass


def pool(a, b):
    """Two independent blocks are averaged before clipping."""
    values = (a[0][:, :, None] + b[0][:, None, :]) / 2
    weights = a[1][:, :, None] * b[1][:, None, :]
    return values.reshape(len(values), -1), weights.reshape(len(weights), -1)


def moments(start, law):
    delta, mass = law
    values = start[:, None] + delta
    clipped = np.clip(values, 0., 1.)
    mean = np.sum(mass * clipped, axis=1)
    variance = np.sum(mass * (clipped - mean[:, None])**2, axis=1)
    clip_rate = float(np.mean(np.sum((values != clipped) * mass, axis=1)))
    return mean, variance, clip_rate


def known(value):
    return value, np.zeros_like(value), 0.


def forecast(old, current, move):
    predictions = {}
    laws = {}
    for name, (p, jac, _) in (("old", old), ("new", current)):
        slope = jac @ move
        exact = (p * (1 - p) * slope)[:, None]
        laws[name] = block(p, slope)
        predictions[name + "_exact"] = moments(current[0], (exact, np.ones_like(exact)))
        predictions[name + "8"] = moments(current[0], laws[name])
        predictions[name + "16"] = moments(current[0], pool(laws[name], laws[name]))
    predictions["blend"] = moments(current[0], pool(laws["old"], laws["new"]))
    return predictions


def score(prediction, target):
    """Center across tasks. Independent probe noise loses 1/Q of its variance."""
    mean, variance, clipping = prediction
    error = (mean - target) * 100
    variance_pp2 = 1e4 * variance.mean()
    noise = (1 - 1 / len(error)) * variance_pp2
    mean_loss = float(error.var())
    loss = mean_loss + noise
    raw = float(np.mean(error**2)) + variance_pp2
    require(np.isfinite([loss, raw, clipping]).all() and raw + 1e-10 >= loss,
            "Invalid expected losses")
    return dict(expected_cmse_pp2=float(loss), root_expected_cmse_pp=math.sqrt(loss),
                expected_mse_pp2=float(raw), mean_forecast_cmse_pp2=mean_loss,
                centered_probe_variance_pp2=float(noise), clip_probability=clipping)


def controls():
    # Independently form the centered covariance from the eight outcomes.
    for k in range(9):
        rewards = (np.arange(8) < k).astype(float)
        close((rewards - rewards.mean()) @ (rewards - 0.37) / 7, COEFF[k], "Score identity")
    p = np.array([0.2, 0.91])
    target = np.array([0.38, 0.83])
    a = block(p, np.array([-2., 1.5]))
    means = moments(p, a)
    calculated = score(means, target)
    # Enumerate both questions jointly with clipping as a separate check.
    direct = 0.
    for i in range(9):
        for j in range(9):
            pred = np.clip(p + [a[0][0, i], a[0][1, j]], 0., 1.)
            direct += a[1][0, i] * a[1][1, j] * np.var(100 * (pred - target))
    close(calculated["expected_cmse_pp2"], direct, "Centered risk control")
    small = block(p, np.array([0.03, 0.05]))
    one = moments(p, small)
    two = moments(p, pool(small, small))
    close(one[0], two[0], "Averaging changed unclipped expectation")
    close(one[1], 2 * two[1], "Independent variance halving")


def path_result(item, read):
    ident = item["trajectory_id"]

    old = read_state(read, 50)
    now = read_state(read, 75)
    archived = read("periodic_forecast_075.json")
    require(archived["checkpoint"] == 75 and archived["target_end"] == 100
            and archived["trajectory_id"] == ident, "Wrong frozen forecast")
    deployable = forecast(old, now, now[2] - old[2])
    deployable["hold"] = known(now[0])
    for label, cadence, step in (("kernel_old", "50", 50), ("kernel_new", "25", 75)):
        source = archived["predictions"][cadence]
        require(source["kernel_step"] == step, "Wrong kernel age")
        curve = np.asarray(source["curve"])
        require(curve.shape == (26, Q), "Kernel forecast shape")
        close(curve[0], now[0], "Kernel start disagrees")
        deployable[label] = known(curve[-1])

    # Endpoints are consulted strictly after all forward predictions are formed.
    actual = read_state(read, 100)
    target = read("targets.json")
    for field, value in item.items():
        require(target[field] == value, f"Trajectory metadata {field}")
    group, init, rep = item["group_index"], item["init_index"], item["replicate"]
    seed = 2026112900 + group
    init_seed = 910000 + 3 * group + init
    stream = [620020261130, group, init, rep + 1] if rep is not None else None
    require(target["task_seed"] == seed and target["init_seed"] == init_seed
            and target["sampling_seed_sequence_entropy"] == stream, "Seed audit")
    for step, state in ((50, old), (75, now), (100, actual)):
        close(target["probability_curve"][step], state[0], "Stored target differs")
    hindsight = forecast(old, now, actual[2] - now[2])
    methods = {name: score(pred, actual[0]) for name, pred in deployable.items()}
    methods.update({"hindsight_" + name: score(pred, actual[0]) for name, pred in hindsight.items()})
    tag = dict(trajectory=ident, stratum="sampled" if rep is not None else "mean",
               group=group, task_seed=seed, init=init, init_seed=init_seed,
               sampling_stream=json.dumps(stream))
    return tag, methods


def ci(values):
    values = np.array(values, dtype=float)
    require(values.shape == (32,) and np.isfinite(values).all(), "Independent group audit")
    m = float(values.mean())
    half = float(T31 * values.std(ddof=1) / math.sqrt(32))
    return dict(mean=m, lo=m-half, hi=m+half,
                positive_groups=int((values > 0).sum()), groups=len(values))


def summarize(group_rows):
    result = {}
    for kind, reference in ANCHORS.items():
        by_method = defaultdict(list)
        for row in group_rows:
            if row["stratum"] == kind:
                by_method[row["method"]].append(row)

        def col(method, metric):
            rows = by_method[method]
            require([r["group"] for r in rows] == list(range(1, 33)), "Group ordering")
            return np.array([r[metric] for r in rows])

        methods = {m: {metric: ci(col(m, metric)) for metric in METRICS} for m in by_method}
        close([methods[m]["root_expected_cmse_pp"]["mean"] for m in ("kernel_old", "kernel_new")],
              reference, "Mismatch to prior 75→100 archive")
        contrasts = {}
        pairs = [("kernel_old", "kernel_new"), ("old_exact", "new_exact"),
                 ("old8", "new8"), ("old16", "new16"), ("old16", "new8"),
                 ("old16", "blend"), ("new8", "new16"), ("old8", "old16"),
                 ("hold", "new16"), ("hold", "new_exact"), ("new8", "new_exact"),
                 ("new16", "new_exact"), ("new_exact", "kernel_new"),
                 ("hindsight_old_exact", "hindsight_new_exact"),
                 ("hindsight_old16", "hindsight_new16"),
                 ("hindsight_old16", "hindsight_new8"),
                 ("new_exact", "hindsight_new_exact"), ("new16", "hindsight_new16")]
        for a, b in pairs:
            contrasts[f"{a}_minus_{b}"] = {metric: ci(col(a, metric) - col(b, metric))
                                             for metric in METRICS[:3]}
        result[kind] = dict(methods=methods, paired_contrasts=contrasts)
    return result


def csv_bytes(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def archived_paths(archive):
    require(sha(archive) == ARCHIVE_SHA, "Wrong input ZIP")
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("output_manifest.json"))["files"]

        def read(name):
            raw = z.read(name)
            metadata = manifest[name]
            require(len(raw) == metadata["bytes"] and
                    hashlib.sha256(raw).hexdigest() == metadata["sha256"], name)
            return json.loads(raw)

        index = read("completed_trajectory_index.json")
        protocol = read("protocol.json")
        require(protocol["grid"]["task_seeds"] == list(range(2026112901, 2026112933))
                and protocol["rng"]["sampling_root"] == 620020261130, "Unexpected protocol")
        require(not read("failures.json") and len(index) == 480, "Incomplete input")
        for item in index:
            ident = item["trajectory_id"]
            yield item, lambda name, prefix=ident: read(f"trajectories/{prefix}/{name}")


def aggregate(paths):
    path_rows = []
    bins = defaultdict(lambda: defaultdict(list))
    remaining = {f"g{g:02d}_i{i}_{r}" for g in range(1, 33) for i in range(3)
                 for r in ["mean", "stoch0", "stoch1", "stoch2", "stoch3"]}
    for counter, (item, read) in enumerate(paths, 1):
        ident = item["trajectory_id"]
        require(ident in remaining, f"Duplicate or unknown trajectory {ident}")
        remaining.remove(ident)
        tag, methods = path_result(item, read)
        for name, scores in methods.items():
            path_rows.append({**tag, "method": name, **scores})
            bins[tag["stratum"], tag["group"], name][tag["init"]].append(scores)
        if counter % 80 == 0:
            print("Scored paths", counter, flush=True)
    require(not remaining, f"Missing {len(remaining)} paths")
    group_rows = []
    for (kind, group, name), inits in sorted(bins.items()):
        require(set(inits) == {0, 1, 2} and
                all(len(rows) == (1 if kind == "mean" else 4) for rows in inits.values()),
                "Incomplete nested group")
        row = dict(stratum=kind, group=group, task_seed=2026112900 + group, method=name)
        for key in METRICS:
            row[key] = float(np.mean([np.mean([r[key] for r in rows])
                                      for rows in inits.values()]))
        group_rows.append(row)
    return path_rows, group_rows


def reference_groups():
    with (DATA / "group_metrics.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("group", "task_seed"):
            row[key] = int(row[key])
        for key in METRICS:
            row[key] = float(row[key])
    return sorted(rows, key=lambda r: (r["stratum"], r["group"], r["method"]))


def check_groups(rows, reference=None):
    """Check the entire grid before using sampled groups to reconstruct Figure 2."""
    def key(row):
        return row["stratum"], row["group"], row["task_seed"], row["method"]

    expected = {(kind, group, 2026112900 + group, method)
                for kind in ANCHORS for group in range(1, 33) for method in METHODS}
    require(len(rows) == len(expected), "Group table size")
    if reference is not None:
        published = {key(row): row for row in reference}
        require(len(reference) == len(expected) and published.keys() == expected,
                "Unexpected published group table")
    for row in rows:
        k = key(row)
        require(k in expected, f"Duplicate or unexpected group row {k}")
        expected.remove(k)
        for metric in METRICS:
            value = row[metric]
            require(math.isfinite(value) and value >= 0, f"Invalid {metric} for {k}")
            if reference is not None:
                target = published[k][metric]
                require(abs(value - target) <= 1e-10,
                        f"{k} {metric}: observed {value}, expected {target}")
        require(row["clip_probability"] <= 1, f"Invalid clipping rate for {k}")
        close(row["mean_forecast_cmse_pp2"] + row["centered_probe_variance_pp2"],
              row["expected_cmse_pp2"], f"Loss decomposition {k}")
    results = summarize(rows)
    sampled = results["sampled"]["methods"]
    losses = {(r["group"], r["method"]): r["expected_cmse_pp2"] for r in rows
              if r["stratum"] == "sampled"}
    for group in range(1, 33):
        require(losses[group, "new16"] < losses[group, "old16"] < losses[group, "new8"],
                f"Figure 2 ranking differs for sampled group {group}")
    budget = []
    with (DATA / "figure1_budget.csv").open(newline="", encoding="utf-8") as f:
        original = list(csv.DictReader(f))
    require([r["method"] for r in original] == list(BUDGET), "Budget method list")
    for method, reference_row in zip(BUDGET, original):
        row = {"method": method}
        for field, metric in COMPONENTS.items():
            row[field] = sampled[method][metric]["mean"]
            close(row[field], float(reference_row[field]), f"{method} {field}", tol=1e-10)
        budget.append(row)
    return results, budget


def save(out, files):
    files["sha256.json"] = json.dumps(
        {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}, indent=2
    ).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        tmp = Path(folder) / "replay.zip"
        with ZipFile(tmp, mode="w", compression=ZIP_DEFLATED) as z:
            for name, data in files.items():
                z.writestr(name, data)
        with ZipFile(tmp) as z:
            require(z.testzip() is None, "Corrupt output ZIP")
        require(not out.exists(), f"File already exists: {out}")
        tmp.replace(out)
    print("Saved", out, "SHA-256", sha(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="Check published tables only")
    mode.add_argument("--regenerate", action="store_true", help="Train from the original seeds")
    mode.add_argument("--archive", type=Path, help="Replay the original trajectory ZIP")
    parser.add_argument("--out", type=Path, help="New output ZIP for either replay mode")
    args = parser.parse_args()
    if args.check_only and args.out:
        parser.error("--check-only does not write output, please omit --out")
    if not args.check_only and not args.out:
        parser.error("--archive and --regenerate require an output ZIP specified by --out")
    if args.out and args.out.exists():
        parser.error(f"Choose a new output path. {args.out} already exists.")
    reference = reference_groups()
    if args.check_only:
        results, budget = check_groups(reference)
        print("Checked the published group table and Figure 2 decomposition only.")
    else:
        controls()
        files = {"replay.py": SOURCE.read_bytes()}
        if args.archive:
            paths = archived_paths(args.archive)
            provenance = dict(mode="archived", input_sha256=ARCHIVE_SHA)
        else:
            import scipy
            from training import regenerated_paths

            paths = regenerated_paths()
            files["training.py"] = SOURCE.with_name("training.py").read_bytes()
            provenance = dict(mode="regenerated", scipy=scipy.__version__)
        path_rows, group_rows = aggregate(paths)
        results, budget = check_groups(group_rows, reference)
        summary = dict(status="complete", window=[75, 100], old_step=50, new_step=75,
                       python=platform.python_version(), numpy=np.__version__, paths=480,
                       groups=32, provenance=provenance, strata=results,
                       checks="Verified group metrics and loss decomposition against release tables",
                       intervals="Pointwise paired 95% t intervals over 32 task groups, df 31")
        files.update({"summary.json": json.dumps(summary, indent=2, allow_nan=False).encode(),
                      "group_metrics.csv": csv_bytes(group_rows),
                      "path_metrics.csv": csv_bytes(path_rows),
                      "figure1_budget.csv": csv_bytes(budget)})
        save(args.out, files)

    print("Sampled paths, centered loss in squared percentage points")
    for row in budget:
        print(f"{row['method']:>10}  {row['loss_of_mean_pp2']:.4f} + "
              f"{row['probe_variance_pp2']:.4f} = {row['expected_loss_pp2']:.4f}")
    for kind, result in results.items():
        for second in ("new16", "new8"):
            pair = f"old16_minus_{second}"
            gap = result["paired_contrasts"][pair]["expected_cmse_pp2"]
            print(f"{kind} {pair}  {gap['mean']:+.4f} "
                  f"[{gap['lo']:+.4f}, {gap['hi']:+.4f}]")


if __name__ == "__main__":
    main()
