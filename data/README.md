# Numerical records

[Verification guide](../docs/reproduction.md) · [Check the main table](../analysis/verify.py)

### Keys

- `old` = Early (gradient at step 8), `new` = Current (gradient at step 16). A 16-probe estimate averages two independent batches of eight.
- `first` and `repeat` = A and B, two probe sets on the same training path. Both use the same starting answers and later evaluations.
- `end` is the endpoint step, either 24 or 48. Subtract 16 to get the horizon. Question IDs are zero-based GSM8K split indices.
- `scope=three` is the main table. Other scopes give each seed separately or the first two runs. The 144 paired cases share 24 questions across three paths and two sets.
- Probabilities are fractions. Error differences are in squared percentage points (pp²). Relative errors are centered across questions separately within each path and set.

### Original forecast records

Each [lock directory](locks) contains two forecasts with the same starting counts, block projections and both probe sets. `commit.json` stores SHA-256 digests of the forecast files. Each `complete*.json` references the commit and its corresponding `score*.json`, which records the endpoint counts. `seen*.json` and `state*.json` contain the train and test pass counts, respectively. These are numerical records from the original runs. Git preserves their exact bytes.

### Appendix F · Actual weight changes

[Diagnostic records](diagnostics/hindsight.csv) · [Recalculate the comparison](diagnostics/verify.py)

This check uses future weights. Keep it separate from the forecasts locked at step 16 in Table 1. The 288 rows cover the same 24 questions across three training runs, two probe sets and two horizons. Here, `horizon` counts steps since step 16. The two methods use their original gradient estimates with the realized move to step 24 or 48. The last three columns are probabilities.

From the repository root, run `python data/diagnostics/verify.py` with NumPy installed. It scores both methods, resamples questions with the three runs fixed, and checks the post hoc decomposition in Appendix F. It uses saved predictions and endpoint counts. Recomputing the projections themselves would require the original gradient vectors and weights.

### Derived tables

| File | Contents |
|---|---|
| [by_item.csv](by_item.csv) | 288 item/run/set/horizon rows including the post hoc corrections. `u` is the Current 16 correction before clipping. `u_other` uses the other probe set. |
| [question_predictions.csv](question_predictions.csv) | Prospective rows with starting and endpoint counts out of 128. |
| [methods_new.csv](methods_new.csv) | Centered and raw errors by method. RMSE takes the square root within a set before averaging. |
| [paired_new.csv](paired_new.csv) | First method minus second. `q025` and `q975` are percentile endpoints. The separate bounds condition on the forecasts. |
| [by_set.csv](by_set.csv) · [loo_all.csv](loo_all.csv) | Probe-set contrasts and every re-centered omission. |
| [probe_cases.csv](probe_cases.csv) | The four block counts per checkpoint pair and exact matches with Hold. |
| [example.json](example.json) | Figure 1 input including the worked example’s batch scores and projections. |
| [group_metrics.csv](group_metrics.csv) · [contrasts.json](contrasts.json) · [figure1_budget.csv](figure1_budget.csv) | Binary replay results and Figure 2 inputs. The budget filename predates final figure numbering. |
| [probe_decomposition.csv](probe_decomposition.csv) · [noise_diagnostics.csv](noise_diagnostics.csv) | Archived variance components and endpoint diagnostics. |
| [measured_costs.csv](measured_costs.csv) · [overfit.csv](overfit.csv) | Probe timing and split-level performance summaries. |
| [grading](grading) | Numeric flags for the reward and ambiguity audit. |

`count_only` pools 128 starting answers with the 16 Current probes. `pooled_plus` adds the same set’s gradient correction to this pooled estimate. `pooled_swap` uses the other set’s correction. Both corrections were analyzed after the main results. The original forecast hashes cover the prospective methods only.

The release omits generated text, model checkpoints, full gradient vectors, personal runtime logs and private course materials. The numerical records support rescoring without redistributing these files. The earlier poster planning simulations are excluded from the 7B records.
