"""Verify the hindsight diagnostic from saved values. Requires NumPy."""
from pathlib import Path
import csv
import numpy as np

with Path(__file__).with_name("hindsight.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

for h in (8, 32):
    keep = [row for row in rows if int(row["horizon"]) == h]
    assert len(keep) == 3 * 2 * 24
    assert [r["test_id"] for r in keep] == [r["test_id"] for r in keep[:24]] * 6

    def block(key):
        return np.array([float(r[key]) for r in keep]).reshape(6, 24)

    obs = 100 * block("end_passes") / block("end_n")
    hold = 100 * block("hold")
    early = 100 * block("early16_actual_move")
    current = 100 * block("current16_actual_move")
    ix = np.random.default_rng(2026121209).integers(24, size=(10_000, 24))

    def bootstrap(f):
        return np.var((f - obs)[:, ix], axis=-1).mean(axis=0)

    def spread(x):
        return np.var(x, axis=-1).mean()

    gap = spread(early - obs) - spread(current - obs)
    squared_shifts = spread(early - hold) - spread(current - hold)
    cross = 2 * np.mean((early - current) * ((hold - obs) - (hold - obs).mean(axis=1, keepdims=True)))
    assert np.isclose(gap, squared_shifts + cross)
    print(h, "steps. All results in squared percentage points.")
    print("Centered MSE (Early, Current)", spread(early - obs), spread(current - obs))
    print("Early minus Current", gap)
    print("Pointwise question interval", np.quantile(bootstrap(early) - bootstrap(current), [.025, .975]))
    print("Mean squared centered shifts from Hold", spread(early - hold), spread(current - hold))
    print("Squared shift difference, cross term", squared_shifts, cross)
