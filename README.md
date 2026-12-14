<div align="center">

# Do Later Gradients Improve Forecasts of Per-Question Progress under GRPO?

**Zihua Meng** &nbsp;·&nbsp; University of Pennsylvania &nbsp;·&nbsp; CIS 6200

[Verify the results](#verify-the-results) &nbsp; · &nbsp; [Paper guide](docs/reproduction.md) &nbsp; · &nbsp; [Binary network](experiments/synthetic) &nbsp; · &nbsp; [7B on Colab](experiments/grpo) &nbsp; · &nbsp; [Data](data)

</div>

A model’s average score can stay flat while individual questions get harder for it. Can a **fresh gradient** tell us which questions will improve over the next few training steps better than a gradient we already saved?

![Forecast error differences with 95% intervals. In the binary network, a matched comparison favors Current by 2.001 squared percentage points. Halving its sample favors Early by 3.424. Both 7B intervals span zero.](docs/assets/comparison.svg)

**The number of answers entering each estimate changed the conclusion.** In the binary network, the fresh gradient had lower expected error in all 32 groups at 16 answers per estimate. Halving only its sample reversed all 32 comparisons. Predicting no change still beat both sampled methods on average.

**On 24 held-out GSM8K questions, the benefit of refreshing remained unclear.** At eight steps, the paired gap was +0.031 pp², with a 95% question bootstrap interval of [−0.290, +0.349]. The interval conditions on three training runs. It leaves room for an improvement or a loss.

## Verify the results

Run these commands with Python 3.10 or later. The quick check reads the published numerical records using only the standard library. It needs no GPU, model download or API key.

```bash
git clone https://github.com/ZihuaMeng/CIS-6200-Final-Project.git
cd CIS-6200-Final-Project
python analysis/verify.py
python -m unittest discover -s tests -v
```

The script checks the forecast hashes, rebuilds predictions from saved gradient projections, and scores them against the same later answers. It also checks all 24 question omissions for each main contrast, the synthetic group comparisons and the grading audit. The default command displays archived bootstrap intervals. With NumPy installed, `python analysis/verify.py --bootstrap` recomputes them.

## What changes between the two forecasts?

**Early** uses the gradient at step 8. **Current** uses the gradient at step 16. Both start from the same pass rate estimated at step 16 and assume the next eight steps repeat the previous weight change. The gradient estimates how sensitive a question’s pass rate is to that move.

<img src="docs/assets/fig1_design.png" width="780" alt="Worked example. At both checkpoints, 13 out of 16 probes pass. From the same 84.11 percent starting estimate, Early forecasts 84.56 percent and Current forecasts 83.90 percent at step 24.">

The two probe sets share a training path and evaluation answers. Each set has different sampled answers for estimating gradients. On **71 of 144** question/run/set cases, all 32 probes across the two checkpoints had the same grade. Both forecasts then matched the no-change baseline at both horizons.

## Main comparison

Centered mean squared error measures how accurately each forecast predicts changes **relative to the group average**. A common error on every question disappears. Values are in squared percentage points (pp²). Lower is better.

| Forecast | Information added to 128 starting answers | 8 steps · primary | 32 steps |
|:---|:---|---:|---:|
| Early 16 | 16 earlier answers, with gradients | 10.356 | 9.494 |
| Current 16 | 16 current answers, with gradients | 10.325 | 8.752 |
| Current 8 | 8 current answers, with gradients | 10.646 | 9.957 |
| Hold | None | 10.100 | 8.868 |
| Count | 16 current answers, counted | 9.619 | 8.505 |
| Count + gradient | Same 16 answers, counted and differentiated | 9.850 | 8.410 |

The last row is a **post hoc** check. For a fixed set of 144 answers, adding the gradient correction raised estimated loss by 0.231 at eight steps and lowered it by 0.094 at 32. Both intervals include zero. Differences use unrounded losses.

<details>
<summary><b>Figure 2 · What changed when the fresh sample was cut in half?</b></summary>

![Figure 2 compares matched and unmatched gradient estimates across 32 synthetic groups, then separates mean forecast error from sampling variance.](docs/assets/fig2_budget.png)

The variance term rose from 6.75 to 12.31 pp². [Reproduce the binary replay](experiments/synthetic).

</details>

<details>
<summary><b>Figure 3 · How much does one question matter?</b></summary>

![Figure 3 shows probe-set differences within training paths and paired losses after removing one question at a time.](docs/assets/fig3_pairs.png)

Omitting question 1158 changes the sign at both horizons. All 24 questions remain in the main analysis. [See the full omission table](data/loo_all.csv).

</details>

## Reproduction paths

| Goal | Start here | Resource |
|:---|:---|:---|
| Check the report against saved measurements | [Analysis and tests](docs/reproduction.md) | Python standard library |
| Rebuild all three figures | [Plotting script](analysis/figures.py) | NumPy and Matplotlib |
| Replay the 32 synthetic groups | [Seeded replay](experiments/synthetic) | CPU, NumPy and SciPy |
| Reconstruct the panel and rerun the 7B study | [Colab instructions](experiments/grpo) | NVIDIA L4 |
| Recount the grading checks | [Numeric flags and their meaning](data/grading) | Python standard library |

### Scope

The experiment uses a simplified GRPO update on Qwen2.5-7B-Instruct with low-rank adapters and 32 training questions. Only nine of the 24 scheduled steps across the three primary windows moved the weights. These results do not establish equivalence, a refresh schedule or a policy for selecting questions to review.

The release includes code and numerical observations. Obtain [GSM8K](https://github.com/openai/grade-school-math) and [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) from their upstream sources under their respective terms. The [data guide](data/README.md) describes what the records can verify and what would require another training run.
