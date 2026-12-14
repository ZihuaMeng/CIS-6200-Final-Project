# Grading audit for Appendix G and Table 7

From the repository root, run

```sh
python analysis/audit_grading.py
```

The script uses the Python standard library. It reads the three CSVs here, prints the
table and audit counts, and exits with an error if any check fails. It does no
training, sampling or grading.

## Records and keys

The records come from three 48-step runs. Each step used four training
questions with four samples per question. A step is keyed by `(seed, step)`.
Add `question` to identify a group and `sample` to identify an answer within
that group. Steps start at 1. Question IDs are zero-based row indices within
the relevant GSM8K split. Sample indices start at 0.

| File | Rows | Fields and origin |
| --- | ---: | --- |
| [steps.csv](steps.csv) | 144 | `seed, step, displacement`. The last field is the measured adapter displacement from the original update log. A step moved if this value is positive. |
| [groups.csv](groups.csv) | 576 | `seed, step, question, status_0, …, status_3`. The four training grades are in sample order. The 86 mixed groups were cross-checked against the saved mixed-group audit. |
| [reviews.csv](reviews.csv) | 534 | `source, seed, step, question, sample, status` and four review flags. These are numerical fields from the blinded reading records after matching them to the grading key. |

### Status codes

| Code | Recorded grader decision |
| ---: | --- |
| 0 | Accepted |
| 1 | Length cap |
| 2 | Answer position or unit check failed |
| 3 | Wrong value |
| 4 | Qualified claim, grouped with code 2 for format checks |

### Review sources

| Code | Split | Selection |
| ---: | --- | --- |
| 0 | Train | All 344 answers in the 86 mixed groups |
| 1 | Test | First two answers in block 0 per question and run at step 48, 144 answers |
| 2 | Test | Rereadings of all 22 flagged records from steps 16 and 24 |
| 3 | Test | Rereadings of 24 sampled agreements from steps 16 and 24 |

The review flags use 1 for yes and 0 for no. `numeric_match` indicates that
the AI reader's extracted number matched the reference. `uncertain_ending`
marks five potentially unfinished equations identified before joining the
grading key. `ambiguous` records the reader's ambiguity label.
`same_claim` indicates agreement with the previous reading, with −1 where
there was no previous reading. The files omit prompts, responses,
extracted numbers and reference answers. They support recounting the
decisions. Independent rereading would require the original text.

## How to interpret the counts

For Table 7, take only groups with both passes and rejections. Within each
moving step, pool the rejection reasons across those groups. Count a step
once under its single reason or under **Multiple**. The script checks that
the set of steps with a mixed group matches the measured moving steps in
these runs. The three time windows overlap.

The uncertain-ending check treats three training and two test readings as
missing. Two of the three training readings were matches. The rejected
training count drops from 43 to 41, while the step-48 count stays at 14.

A separate check accepts only the 19 uncapped training matches that failed
format checks. On the same answers, 16 of the 86 mixed groups would become
unanimous. A step loses all observed contrast only when **every** mixed
group in it becomes unanimous. This happens on 13 of 67 moving steps.
All original grades remain fixed in the data.

An AI reader's numerical match cannot establish semantic correctness.
The selection does not support an overall grader error rate. These counts
also cannot measure gradient magnitudes or predict how a retrained model
would answer.
