"""Prospective forecasts, paired endpoint contrasts, and separate hindsight checks.

The two probe sets use disjoint draws but exactly the same evaluation answers.
Every set receives its own squared loss before averaging within each seed.
"""
from __future__ import annotations

import math
import numpy as np


STATE_N = 128
PROBE_N = 8
SETS = ("first", "repeat")
METHODS = ("hold", "old16", "new16", "old8", "new8", "blend", "count_only")
CONTRASTS = (
    ("old16", "new16"),  # Primary at horizon 8
    ("old16", "new8"),   # Poster schedule, including the sunk early measurement
    ("old8", "new8"),
    ("old8", "old16"),
    ("new8", "new16"),
    ("new8", "blend"),
    ("old16", "blend"),
    ("hold", "old16"),
    ("hold", "new16"),
    ("hold", "new8"),
    ("hold", "blend"),
    ("hold", "count_only"),
    ("count_only", "new16"),
)
PRIMARY = "old16_minus_new16"
BOOTSTRAP_SEED = 2026121209
BOOTSTRAP_DRAWS = 10000


def _counts(values, shape, limit):
    values = np.asarray(values, dtype=np.float64)
    if (values.shape != shape or not np.isfinite(values).all()
            or np.any((values < 0) | (values > limit) | (values != np.floor(values)))):
        raise ValueError(f"Expected integer counts in [0, {limit}] with shape {shape}")
    return values.astype(np.int64)


def _center(x):
    return x - x.mean(axis=-1, keepdims=True)


def _rms(x):
    return np.sqrt(np.mean(np.square(x), axis=-1))


def _project(g, d):
    g = np.asarray(g)
    if g.ndim != 3 or g.shape[1:] != (4, d.size) or g.shape[0] < 2:
        raise ValueError("Expected at least two questions, four blocks and matching coordinates")
    # Reproduce the original fixed-order, float64 reduction one block at a time.
    values = np.array([[np.sum(block.astype(np.float64) * d) for block in row] for row in g])
    if not np.all(np.isfinite(values)):
        raise ValueError("Nonfinite projected gradient")
    return values


def _mixed_diagnostics(wins, gradients):
    zero = ~np.any(np.asarray(gradients) != 0, axis=2)
    result = {"zero_gradient_blocks": int(zero.sum()), "blocks": int(zero.size)}
    if wins is not None:
        mixed = (wins > 0) & (wins < PROBE_N)
        if np.any(~mixed & ~zero):
            raise ValueError("A constant-reward probe had a nonzero centered gradient")
        result.update(mixed_blocks=int(mixed.sum()), mixed_by_question=mixed.sum(axis=1).tolist())
    return result


def _diagnostics(old, new):
    """Projection along the observed eight-step move, before scaling or clipping."""
    shift = 100 * (new - old)
    drift_sq = shift[:, [0, 2]].mean(axis=1) * shift[:, [1, 3]].mean(axis=1)
    old_var = np.var(100 * old, axis=1, ddof=1)
    new_var = np.var(100 * new, axis=1, ddof=1)
    fields = {
        "old8_variance_pp2": old_var,
        "new8_variance_pp2": new_var,
        "projected_drift_squared_estimate_pp2": drift_sq,
        "projected_risk_old16_minus_new8_pp2": drift_sq + old_var / 2 - new_var,
        "projected_risk_old16_minus_new16_pp2": drift_sq + old_var / 2 - new_var / 2,
    }
    return {
        "per_question": {k: v.tolist() for k, v in fields.items()},
        "mean": {k: float(v.mean()) for k, v in fields.items()},
        "old16_probe_set_disagreement_rms_pp": float(100 * _rms(
            old[:, :2].mean(axis=1) - old[:, 2:].mean(axis=1))),
        "new16_probe_set_disagreement_rms_pp": float(100 * _rms(
            new[:, :2].mean(axis=1) - new[:, 2:].mean(axis=1))),
    }


def _make_sets(old, new, state, wins16):
    start = (state + 0.5) / (STATE_N + 1)
    unbounded, predictions, clipping, disagreement = {}, {}, {}, {}
    for label, first in zip(SETS, (0, 2)):
        block_pair = slice(first, first + 2)
        raw = {
            "hold": start,
            "old16": start + old[:, block_pair].mean(axis=1),
            "new16": start + new[:, block_pair].mean(axis=1),
            "old8": start + old[:, first],
            "new8": start + new[:, first],
            "blend": start + (old[:, first] + new[:, first]) / 2,
            "count_only": (state + wins16[:, block_pair].sum(axis=1) + 0.5)
                          / (STATE_N + 2 * PROBE_N + 1),
        }
        unbounded[label] = {k: v.tolist() for k, v in raw.items()}
        clipped = {k: np.clip(v, 0, 1) for k, v in raw.items()}
        predictions[label] = {k: v.tolist() for k, v in clipped.items()}
        clipping[label] = {k: int(np.sum((v < 0) | (v > 1))) for k, v in raw.items()}
        disagreement[label] = {
            a + "_minus_" + b: float(100 * _rms(_center(clipped[a] - clipped[b])))
            for a, b in CONTRASTS
        }
    return dict(predictions=predictions, unbounded=unbounded, clipped_counts=clipping,
                centered_rmse_gap_upper_bound_pp=disagreement)


def freeze_predictions(g8, g16, d, state16, horizon, probe_wins16, probe_wins8=None):
    """d is the past net movement theta16 - theta8. No inputs from future steps."""
    d = np.asarray(d, dtype=np.float64)
    if horizon not in (8, 32) or d.ndim != 1 or not d.size or not np.isfinite(d).all():
        raise ValueError("Expected an eight- or 32-step horizon and finite past movement")
    old = _project(g8, d)
    new = _project(g16, d)
    if old.shape != new.shape:
        raise ValueError("Inconsistent gradient blocks")
    state = _counts(state16, (old.shape[0],), STATE_N)
    wins16 = _counts(probe_wins16, old.shape, PROBE_N)
    wins8 = None if probe_wins8 is None else _counts(probe_wins8, old.shape, PROBE_N)
    multiplier = horizon / 8
    return dict(
        origin=16, horizon=int(horizon), target=16 + int(horizon), kind="prospective",
        n_each=STATE_N, state_wins=state.tolist(), probe_wins16=wins16.tolist(),
        probe_wins8=None if wins8 is None else wins8.tolist(),
        block_projection_past_eight_steps={"old": old.tolist(), "new": new.tolist()},
        mixed_probes={"old": _mixed_diagnostics(wins8, g8), "new": _mixed_diagnostics(wins16, g16)},
        projection_diagnostics_past_eight_steps=_diagnostics(old, new),
        **_make_sets(old * multiplier, new * multiplier, state, wins16),
    )


def _arrays(forecasts, endpoint_wins_by_seed):
    if not forecasts or len(forecasts) != len(endpoint_wins_by_seed):
        raise ValueError("Need one score endpoint per forecast")
    ref = forecasts[0]
    for forecast in forecasts:
        if any(forecast.get(key) != ref.get(key) for key in
               ("origin", "horizon", "target", "kind", "question_ids")):
            raise ValueError("Cannot combine different questions, horizons, or hindsight conditions")
    q = len(ref["state_wins"])
    if q < 2:
        raise ValueError("At least two questions are required")
    counts = _counts(endpoint_wins_by_seed, (len(forecasts), q), STATE_N)
    # Leading axes index training seed and probe set. Final axis indexes questions.
    predictions = {
        m: np.asarray([[f["predictions"][s][m] for s in SETS] for f in forecasts],
                      dtype=np.float64)
        for m in METHODS
    }
    for m, p in predictions.items():
        if p.shape != (len(forecasts), len(SETS), q) or not np.all((p >= 0) & (p <= 1)):
            raise ValueError(f"Invalid frozen probabilities for {m}")
    return predictions, counts[:, None, :] / STATE_N


def _contrast(a, b, y):
    """a, b, y in probabilities. Set axis is shared within each seed's endpoint."""
    delta = float(1e4 * np.mean((a - y) ** 2 - (b - y) ** 2))
    seeds, _, q = a.shape
    # The coefficient of each independent endpoint draw uses the average
    # prediction difference across sets. Its constant term averages losses.
    weights = (a - b).mean(axis=1) / (seeds * q)
    half = 1e4 * math.sqrt(2 * math.log(40) * float(np.sum(weights ** 2)) / STATE_N)
    mean_gap = float(100 * np.mean(_rms(a - y) - _rms(b - y)))
    ceiling = float(100 * np.mean(_rms(a - b)))
    if abs(mean_gap) > ceiling + 1e-10:
        raise ArithmeticError("RMSE difference exceeds the prediction disagreement")
    return dict(difference_pp2=delta, endpoint_halfwidth95_pp2=half,
                lower_pp2=delta - half, upper_pp2=delta + half,
                mean_rmse_difference_pp=mean_gap, mean_rmse_gap_upper_bound_pp=ceiling)


def _summarize(predictions, y):
    methods, paired = {}, {}
    for name, p in predictions.items():
        error = 100 * (p - y)
        centered = _center(error)
        methods[name] = {
            "raw_rmse_pp": float(_rms(error).mean()),
            "centered_rmse_pp": float(_rms(centered).mean()),
            "raw_mse_pp2": float(np.mean(error ** 2)),
            "centered_mse_pp2": float(np.mean(centered ** 2)),
            "mean_error_pp": float(np.mean(error)),
        }
    for a, b in CONTRASTS:
        left, right = predictions[a], predictions[b]
        paired[a + "_minus_" + b] = dict(
            raw=_contrast(left, right, y),
            centered=_contrast(_center(left), _center(right), _center(y)),
        )
    return dict(methods=methods, paired=paired, primary=paired[PRIMARY]["centered"])


def _question_bootstrap(predictions, y):
    """Resample questions together across all measurements, seeds and methods."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    q = y.shape[-1]
    indices = rng.integers(q, size=(BOOTSTRAP_DRAWS, q))
    draws = {}
    for m, p in predictions.items():
        error = 100 * (p - y)
        losses = np.empty(BOOTSTRAP_DRAWS)
        for i in range(0, BOOTSTRAP_DRAWS, 250):
            sl = slice(i, i + 250)
            # Center again inside each resampled panel, including repetitions.
            losses[sl] = np.var(error[..., indices[sl]], axis=-1).mean(axis=(0, 1))
        draws[m] = losses
    intervals = {
        a + "_minus_" + b: np.quantile(draws[a] - draws[b], [0.025, 0.975]).tolist()
        for a, b in CONTRASTS
    }
    return dict(replicates=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED,
                centered_mse_difference_percentiles_pp2=intervals,
                scope="Resample aligned question IDs, conditional on the observed training runs.")


def aggregate(forecasts, endpoint_wins_by_seed):
    """Aggregate aligned same-horizon seeds, with independent endpoint draws by seed."""
    p, y = _arrays(forecasts, endpoint_wins_by_seed)
    report = _summarize(p, y)
    report.update(
        origin=16, target=forecasts[0]["target"], horizon=forecasts[0]["horizon"],
        kind=forecasts[0]["kind"], seeds=len(forecasts), questions=y.shape[-1],
        contrast=PRIMARY,
        endpoint_scope="Pointwise 95% Hoeffding bounds conditional on questions, runs and forecasts.",
        aggregation="Average losses over probe sets and then seeds. RMSE columns average the set RMSEs.",
        question_bootstrap=_question_bootstrap(p, y),
    )
    return report


def score(forecast, endpoint_wins):
    """Score two probe sets against the same endpoint. Positive gaps favor the second method."""
    p, y = _arrays([forecast], [endpoint_wins])
    report = aggregate([forecast], [endpoint_wins])
    report["endpoint_wins"] = np.asarray(endpoint_wins, dtype=int).tolist()
    report["sets"] = {
        label: _summarize({m: values[:, i:i+1, :] for m, values in p.items()}, y)
        for i, label in enumerate(SETS)
    }
    return report


def hindsight(g8, g16, actual_displacement, forecast, endpoint_wins):
    """Diagnostic only. Use the realized displacement over the full target interval once."""
    delta = np.asarray(actual_displacement, dtype=np.float64)
    if delta.ndim != 1 or delta.size == 0 or not np.isfinite(delta).all():
        raise ValueError("Invalid realized displacement")
    old, new = _project(g8, delta), _project(g16, delta)
    state = _counts(forecast["state_wins"], (old.shape[0],), STATE_N)
    wins16 = _counts(forecast["probe_wins16"], old.shape, PROBE_N)
    retrospective = dict(origin=16, target=forecast["target"], horizon=forecast["horizon"],
                         kind="hindsight_only", state_wins=state.tolist(),
                         **_make_sets(old, new, state, wins16))
    return dict(kind="hindsight_only", forecasts=retrospective,
                results=score(retrospective, endpoint_wins))
