"""Regression tests on fixed records. No model imports, network or random draws."""

import json
import sys
import unittest
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import overview
import verify


class ReleaseChecks(unittest.TestCase):
    def test_main_forecasts(self):
        expected = {24: (0.031, -0.231), 48: (0.743, 0.094)}
        all_ties = []
        for end, (timing, correction) in expected.items():
            labels, errors, ties = verify.score_panel(end)
            all_ties.append(ties)

            def gap(a, b, drop=None):
                return fmean(
                    verify.loss(x, drop) - verify.loss(y, drop)
                    for x, y in zip(errors[a], errors[b])
                )

            self.assertEqual(round(gap("old16", "new16"), 3), timing)
            self.assertEqual(round(gap("count_only", "pooled_plus"), 3), correction)
            self.assertLess(gap("old16", "new16", labels.index("gsm8k_test_1158")), 0)
        self.assertEqual(all_ties[0], all_ties[1])
        self.assertEqual(len(all_ties[0]), 71)

    def test_worked_example(self):
        folder = ROOT / "data/locks/2026121201"
        example = json.loads((ROOT / "data/example.json").read_text())
        for h in (8, 32):
            record = verify.read_checked(folder / f"forecast{h}.json")
            idx = record["question_ids"].index(example["question"])
            self.assertEqual(record["state_wins"][idx], 108)
            prediction = verify.rebuild(record, idx, 0)
            for name, key in (("Early", "old"), ("Current", "new")):
                blocks = record["block_projection_past_eight_steps"][key][idx][:2]
                # The figure independently dots the archived vectors. Summation order
                # differs from the forecast lock at the last FP64 digits.
                for x, y in zip(blocks, example["methods"][name]["block_dots"], strict=True):
                    self.assertAlmostEqual(x, y, delta=1e-14)
                self.assertAlmostEqual(
                    prediction[key + "16"], example["methods"][name]["forecasts"][str(h + 16)]
                )

    def test_center_within_panel(self):
        self.assertEqual(verify.loss([10] * 24), 0)
        e = [4.0, 6.0, 20.0]
        self.assertAlmostEqual(verify.loss(e, 2), 1.0)
        self.assertAlmostEqual(verify.loss(e), verify.loss([x + 25 for x in e]))

    def test_chart_is_current(self):
        self.assertEqual(
            overview.render(), (ROOT / "docs/assets/comparison.svg").read_text(encoding="utf8")
        )

    def test_stored_counts(self):
        rows = verify.rows("probe_cases.csv")
        self.assertEqual(len(rows), 144)
        self.assertEqual(sum(r["both_match_hold_8"] == "True" for r in rows), 71)
        for seed in verify.SEEDS:
            folder = ROOT / "data/locks" / str(seed)
            for step in (0, 16, 24, 48):
                train = verify.read_checked(folder / f"seen{step}.json")
                test = verify.read_checked(folder / f"state{step}.json")
                self.assertEqual((len(train["ids"]), len(test["ids"])), (32, 24))
                ref = next(
                    r
                    for r in verify.rows("overfit.csv")
                    if r["seed"] == str(seed) and r["step"] == str(step)
                )
                self.assertAlmostEqual(
                    fmean(train["wins"]) / train["n"], float(ref["train_pass_rate"])
                )
                self.assertAlmostEqual(
                    fmean(test["wins"]) / test["n"], float(ref["heldout_pass_rate"])
                )


if __name__ == "__main__":
    unittest.main()
