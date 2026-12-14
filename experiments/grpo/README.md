# Train the 7B adapters and forecast GSM8K pass rates

Use this path to repeat the runs in Appendices B and C. The [published measurements](../../data/) support analysis without a GPU.

**Budget.** One Colab NVIDIA L4 generated 41,856 answers in about 19 h 40 min across three runs, roughly 54 compute units at the recorded 2.73 units/hour. Each run took about 4 h 42 min to step 24 and another 1 h 50 min to step 48. Allow 15 GB for weights plus several GB for outputs and archives. Availability and charges vary.

## Run on Colab

Use a **fresh, dedicated L4 runtime**. These commands remove three optional packages in the temporary runtime and install the original pins. Colab supplied PyTorch `2.14.1+cu130` and NumPy (build unrecorded). The runner warns if PyTorch differs. Save the printed revision and versions for restarts.

```python
%cd /content
!git clone --branch main https://github.com/ZihuaMeng/CIS-6200-Final-Project.git
%cd /content/CIS-6200-Final-Project/experiments/grpo
!git rev-parse HEAD
!python -c "import torch, numpy; print(torch.cuda.get_device_name(), torch.__version__, numpy.__version__)"
!python -m pip uninstall -y torchvision torchaudio librosa
!python -m pip install -q -r requirements.txt
!python prepare_data.py
```

Once the 32 train and 24 test rows verify, run the commands **one at a time** in the original order below. Use just the first and third for one seed. The third seed was conditional on remaining compute.

```python
!python -Bu run_l4.py --tasks 2026121201_24 --hours 6
!python -Bu run_l4.py --tasks 2026121202_24 --hours 6
!python -Bu run_l4.py --tasks 2026121201_48 --hours 3
!python -Bu run_l4.py --tasks 2026121202_48 --hours 3
!python -Bu run_l4.py --tasks 2026121203_24 2026121203_48 --hours 8
```

`--hours` applies per invocation and is checked between batches. It cannot cap billing. Save outputs and release the runtime when finished.

**Resuming.** Before disconnecting, download each seed’s latest ZIP and matching `.receipt.json` from `/content/cis_final/`. Cumulative archives at steps 8, 16, 24 and 48 contain selected data, generations and adapters. A caught timeout writes a partial ZIP.

On the same VM, rerun the interrupted command. On a new VM, repeat setup with matching revision, PyTorch and NumPy, upload the pairs to `/content`, then restore one archive per seed. To continue seed 1 from step 24, use

```python
!python restore.py /content/2026121201_step24.zip
!python -Bu run_l4.py --tasks 2026121201_48 --hours 3
```

The aggregate reports sit **outside** the seed ZIPs. Download the files matching `/content/cis_final/aggregate_*.json` separately. To rebuild both full reports after restoring all three completed step-48 archives, run this cell in the same directory as `run_l4.py`.

```python
from prepare_data import ROOT
from report_hosted import combine

runs = [ROOT / str(s) for s in (2026121201, 2026121202, 2026121203)]
for end in (24, 48):
    combine(runs, end, ROOT / f"aggregate_{end}_3.json")
```

This cell needs the full archives, including the audit and hindsight files. To check the original measurements without those archives or Colab, use [the offline analysis](../../analysis/verify.py).

## Checks and interpretation

- [prepare_data.py](prepare_data.py) checks both [GSM8K splits](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data) and the reconstructed input against archived hashes. [panel.json](panel.json) records zero-based IDs, training order and grading rules. Test ranks 1,001–1,024 are recomputed after excluding six pilot and 48 screening questions. A simulation used the first 1,000 eligible items.
- [reward.py](reward.py) grades the final number, format, units and conflicts. Truncation at 256 tokens fails. Preparation runs 336 parser fixtures plus 56 checks each for wrong values and reference-independent extraction.
- [model_core.py](model_core.py) freezes [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) in BF16. The runner verifies prompt tokens and the 180,224 initial FP32 adapter coordinates (seed 20261130). Each step draws four answers per training question for four questions and takes one SGD ascent step at 0.02 with group-standardized rewards.
- [metrics.py](metrics.py) pairs four eight-answer probe blocks at steps 8 and 16 into sets A and B (`first`, `repeat`). They share 128 anchor answers per question and 128 new answers per endpoint. At step 16, `commit.json` locks both forecast hashes. Early and Current map to `old` and `new`. The question bootstrap uses seed 2026121209.
- Keep all completed seed folders together for aggregation. In `aggregate_24_3.json` and `aggregate_48_3.json`, `primary.difference_pp2` gives Early 16 minus Current 16 centered MSE. The original estimates were +0.031 and +0.743 pp². Both bootstrap intervals included zero.

## Release scope

This adaptation of the December 12 package isolates the LoRA and GSM8K routines, replaces the hosted launcher, and adds input, initialization and resume checks. The forecasting module is byte-identical. Historical hashes in the panel describe the original preparation. Prior exposure searches, pilot replay, answer audits and the post hoc Count + gradient analysis are separate. The repackaged code received static checks only. GPU arithmetic and library versions can change draws.
