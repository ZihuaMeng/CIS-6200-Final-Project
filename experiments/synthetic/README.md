# Binary network replay for Figure 2 and Appendix D

Run from the repository root on a CPU. The recorded runs used Python 3.13.18
and NumPy 2.4.6. Regeneration also uses SciPy for `scipy.special.expit`.
The original logs do not record a SciPy version.

```sh
python -m pip install numpy==2.4.6 scipy
python experiments/synthetic/replay.py --check-only
python experiments/synthetic/replay.py --regenerate --out synthetic.zip
```

- `--check-only` reads [group_metrics.csv](../../data/group_metrics.csv),
  checks the group grid, loss decomposition and kernel reference values, and
  reconstructs the sampled-path means in [figure1_budget.csv](../../data/figure1_budget.csv).
  The filename predates the final figure numbering. This mode uses no training
  paths and writes no files.
- `--regenerate` trains from the original seeds. Each of 32 groups has three
  initializations, each with four stochastic paths and one conditional-mean
  path. The two strata are analyzed separately.
- With the original trajectory ZIP (omitted from this release), use
  `python experiments/synthetic/replay.py --archive grpo_cpu_refresh_20261130.zip --out archived.zip`.
  This checks the original SHA-256 and member digests, then skips training.

Both full modes compare six metrics for all 1,088 group rows against the
released table with absolute tolerance `1e-10`. They write a new ZIP with
path and group CSVs, the budget table, `summary.json`, source and checksums.
The summary includes paired 95% Student t intervals over 32 group differences.
Results concern the same 24 training tasks per group. The replay is retrospective.

## Reading the outputs

`old` means Early (step 50) and `new` means Current (step 75). Both forecast
step 100 from the true step-75 rates using the step 50 to 75 displacement.
The `hindsight_` rows use the realized future displacement for diagnostics.
For each task, the replay enumerates nine counts or 81 independent count
pairs, clips each forecast, then computes its moments. Expected centered
loss in pp² equals the centered loss of the mean forecast plus 23/24 of
the average probe variance in pp². Streams are averaged within initialization,
then initializations within group. The published sampled-path gaps for
Early 16 minus Current 16 and Early 16 minus Current 8 are +2.00 and −3.42 pp².

## Provenance and verification

- `training.py` extracts the task, model, updates and two frozen-kernel forecasts
  from the November 30, 2026 `run_cpu_colab.py` and `protocol.json`. It retains
  the three required snapshots in memory and omits the earlier forecast
  windows, timing, plots and hosted-runtime checks.
- `replay.py` adapts the December 12, 2026 `bridge/replay_bridge.py`. The
  probe enumeration, clipping, loss and interval formulas are unchanged.
  The release adds a choice of input, checks against the published tables,
  and a portable output writer. The original archive digest is in `ARCHIVE_SHA`.

The port received static source and syntax checks only. No experiment or
numeric check was rerun during packaging. Differences in numerical libraries
can affect seeded runs. The aggregate checks cannot establish byte-for-byte
identity of the original trajectories.
