# From a reported number to its inputs

[Back to the project](../README.md) · [Data dictionary](../data/README.md)

The quickest way to check the paper starts with the locked projections and answer counts. Run the following commands from the repository root. The paths below separate arithmetic on existing records from generating new model outputs.

### 1. Read the saved records

```bash
python analysis/verify.py
python -m unittest discover -s tests -v
```

The first command checks three sets of forecast hashes and six endpoint records, reconstructs every method in Table 1, and prints the primary and secondary gaps. It recomputes the conditional endpoint bounds, reads the question bootstrap bounds and verifies the omissions. It also checks the group contrasts in Figure 2 and the fixed-answer review in Appendix G. Failures raise errors rather than silently replacing a measurement.

| Report | Starting point | What to check |
|---|---|---|
| Figure 1, Appendix A | [Worked example](../data/example.json) | Run 1, set A, test ID 1021. Two 8-answer blocks per gradient. The figure uses unrounded dot products. |
| Figure 2, Appendix D | [Group metrics](../data/group_metrics.csv) | Pair Early and Current within a group, averaging 12 stochastic paths first. The t interval has 31 degrees of freedom. |
| Tables 1, 4 and 5 | [Forecast records](../data/locks) · [analysis](../analysis/verify.py) | Score each probe set separately. Average over sets within runs, then over runs. Positive Early minus Current favors Current. |
| Figure 3 and Table 8 | [Omissions](../data/loo_all.csv) | Remove one question across all methods, runs and sets. Recenter on the remaining 23. |
| Tables 2 and 3 | [Model setup](../experiments/grpo) · [train and test summaries](../data/overfit.csv) | The 13,952 answers per run include training, evaluations and probes. Check training and test counts separately. |
| Appendix F and Table 6 | [Endpoint noise](../data/noise_diagnostics.csv) · [probe variability](../data/probe_decomposition.csv) | Shared endpoints and repeated probes measure different sources of variation. Split-half diagnostics are archived summaries. |
| Appendix G and Table 7 | [Review flags](../data/grading) · [recount](../analysis/audit_grading.py) | Recount reward contrasts on existing answers, with no change to the original grades. |

### 2. Rebuild intervals and figures

A separate environment is optional. The following commands use Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis/verify.py --bootstrap
python analysis/figures.py
python analysis/overview.py
```

The bootstrap samples 24 aligned question indices with replacement 10,000 times using NumPy seed 2026121209. Each draw preserves the paired methods, probe sets and runs. It estimates sensitivity to which questions were included, conditional on the three paths. The endpoint bounds condition on the questions and forecasts instead. Neither interval includes uncertainty from new training trajectories.

The report plots are written as PDF, PNG and SVG under `build/figures/`. The script uses Times New Roman if installed, then Liberation Serif or DejaVu Serif. Substitution changes text placement. The last command regenerates the README comparison chart from the published tables.

### 3. Distinguish a replication from a recount

The [binary replay](../experiments/synthetic/README.md) can regenerate its training paths using recorded seeds. It evaluates training tasks from their known starting probabilities. In the [7B study](../experiments/grpo/README.md), the 24 questions were held out from the updates and their starting probabilities had to be estimated. A reversal in the first experiment does not identify the cause of a noisy comparison in the second.

The 7B instructions download the pinned data and base model. They include checkpoint recovery and the original software and compute details. A fresh run can differ with runtime, library and hardware changes. Hashes in the released records verify file consistency. They cannot independently establish the time of creation or the accuracy of original model generations and grades.
