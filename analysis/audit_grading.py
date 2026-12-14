"""Reconstruct Table 7 and the fixed-answer grading checks from numeric records."""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple


DATA = Path(__file__).resolve().parents[1] / "data" / "grading"
SEEDS = (2026121201, 2026121202, 2026121203)
PASS, CAP, FORMAT, VALUE, QUALIFIED = range(5)
TRAIN, TEST48, FLAGGED, AGREEMENT = range(4)


class Review(NamedTuple):
    source: int
    seed: int
    step: int
    question: int
    sample: int
    status: int
    numeric_match: int
    uncertain_ending: int
    ambiguous: int
    same_claim: int

    @property
    def group(self):
        return self.seed, self.step, self.question


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label} expected {expected!r}, got {actual!r}")


def rows(name, header):
    with (DATA / name).open(encoding="ascii", newline="") as stream:
        reader = csv.reader(stream)
        check(next(reader), header.split(), name)
        for row in reader:
            check(len(row), len(header.split()), f"{name} line {reader.line_num}")
            yield row


def training():
    moved = set()
    schedule = {(seed, step) for seed in SEEDS for step in range(1, 49)}
    for seed, step, distance in rows("steps.csv", "seed step displacement"):
        key = int(seed), int(step)
        schedule.remove(key)  # Reject duplicate or out-of-schedule steps.
        d = float(distance)
        check(math.isfinite(d) and d >= 0, True, f"displacement at {key}")
        if d > 0:
            moved.add(key)
    check(len(schedule), 0, "missing steps")

    mixed = {}
    groups = defaultdict(set)
    wins = Counter()
    no_pass = Counter()
    header = "seed step question status_0 status_1 status_2 status_3"
    for row in rows("groups.csv", header):
        seed, step, question, *status = map(int, row)
        check(all(s in range(5) for s in status), True, "status code")
        groups[seed, step].add(question)
        n = status.count(PASS)
        wins[n] += 1
        if n == 0:
            no_pass.update(status)
        elif n < 4:
            mixed[seed, step, question] = status

    panel = set().union(*groups.values())
    check((len(panel), len(groups), sum(wins.values())), (32, 144, 576), "training layout")
    for seed in SEEDS:
        for step in range(1, 49):
            check(len(groups[seed, step]), 4, "distinct questions per step")
    check((wins[4], wins[0], len(mixed)), (435, 55, 86), "pass, fail, mixed groups")
    check(no_pass, Counter({CAP: 219, VALUE: 1}), "rejections in all-fail groups")
    check(len({q for _, _, q in mixed}), 12, "questions with a mixed group")
    failures = Counter(s for statuses in mixed.values() for s in statuses if s != PASS)
    check(failures, Counter({CAP: 100, FORMAT: 19, VALUE: 20}), "mixed rejections")
    print(f"Groups: {wins[4]} all pass, {wins[0]} all fail, {len(mixed)} mixed")
    print(
        f"Mixed rejections: {failures[CAP]} cap, {failures[FORMAT]} format, {failures[VALUE]} value"
    )
    return moved, mixed


def table(moved, mixed):
    # Pool the reasons in mixed groups only. Each seed-step gets one class.
    reasons = defaultdict(set)
    for (seed, step, _), statuses in mixed.items():
        reasons[seed, step].update(FORMAT if s == QUALIFIED else s for s in statuses if s)
    check(set(reasons), moved, "steps with contrasts versus measured movement")
    check(
        [sum(s == seed and 17 <= t <= 24 for s, t in moved) for seed in SEEDS],
        [2, 3, 4],
        "steps moved by run in 17-24",
    )

    print("\nSteps    Moved   Mixed groups   Cap only   Format only   Value only   Multiple")
    expected = {
        (17, 24): (9, 24, 12, 5, 2, 0, 2),
        (17, 48): (42, 96, 55, 22, 9, 4, 7),
        (1, 48): (67, 144, 86, 37, 13, 7, 10),
    }
    for (lo, hi), reference in expected.items():
        window = [reasons[s, t] for s, t in moved if lo <= t <= hi]
        n = len(window)
        total = len(SEEDS) * (hi - lo + 1)
        count = sum(lo <= t <= hi for _, t, _ in mixed)
        cap, form, value = (window.count({k}) for k in (CAP, FORMAT, VALUE))
        multi = sum(len(r) > 1 for r in window)
        check((n, total, count, cap, form, value, multi), reference, f"Table 7, {lo}-{hi}")
        print(
            f"{lo:2}-{hi}   {n:2}/{total:<3} {count:12} {cap:10} {form:13} {value:12} {multi:10}"
        )


def reviews(mixed):
    header = "source seed step question sample status numeric_match uncertain_ending ambiguous same_claim"
    data = [Review(*map(int, row)) for row in rows("reviews.csv", header)]
    populations = Counter(r.source for r in data)
    check(
        populations,
        Counter({TRAIN: 344, TEST48: 144, FLAGGED: 22, AGREEMENT: 24}),
        "audit populations",
    )
    check(
        len({(r.source == TRAIN, r.group, r.sample) for r in data}), len(data), "distinct reviews"
    )
    for r in data:
        check(r.status in range(5) and r.seed in SEEDS, True, "status and seed")
        check(
            all(bit in (0, 1) for bit in (r.numeric_match, r.uncertain_ending, r.ambiguous)),
            True,
            "review flags",
        )
        check(r.same_claim in ((0, 1) if r.source >= FLAGGED else (-1,)), True, "reread flag")
        if r.source == TRAIN:
            check(r.sample in range(4), True, "training sample")
            check(r.status, mixed[r.group][r.sample], "original training status")
        else:
            check(
                r.sample in (0, 1) and r.step in ((48,) if r.source == TEST48 else (16, 24)),
                True,
                "test sample and step",
            )
    test = [r for r in data if r.source == TEST48]
    check(len({r.question for r in test}), 24, "test panel size")
    same = Counter(r.source for r in data if r.same_claim == 1)
    check(same, Counter({FLAGGED: 21, AGREEMENT: 23}), "reread agreement")
    check(
        sum(r.same_claim == 0 and r.status == CAP and r.ambiguous for r in data),
        1,
        "ambiguous rereading of truncated answer",
    )
    flagged = [r for r in data if r.uncertain_ending]
    check(Counter(r.source for r in flagged), Counter({TRAIN: 3, TEST48: 2}), "uncertain endings")
    check({r.status for r in flagged}, {CAP}, "uncertain endings were capped")

    print(
        f"\n{len(data)} reviews. Rereading agreement was {same[FLAGGED]}/{populations[FLAGGED]} "
        f"for flagged claims and {same[AGREEMENT]}/{populations[AGREEMENT]} for sampled agreements."
    )
    extra = Counter()
    for source, name, expected in [
        (TRAIN, "Training", (43, 41, 24, 19)),
        (TEST48, "Test at 48", (14, 14, 8, 6)),
    ]:
        matches = [r for r in data if r.source == source and r.status != PASS and r.numeric_match]
        strict = sum(not r.uncertain_ending for r in matches)
        capped = sum(r.status == CAP for r in matches)
        eligible = [r for r in matches if r.status in (FORMAT, QUALIFIED)]
        check((len(matches), strict, capped, len(eligible)), expected, name)
        print(
            f"{name}: {len(matches)} rejected matches, {strict} after withholding uncertain endings, "
            f"{capped} capped, {len(eligible)} eligible format matches"
        )
        if source == TRAIN:
            extra.update(r.group for r in eligible)
        else:
            check(sum(r.question == 990 for r in eligible), 5, "test item 990")
    return extra


def fixed_answers(mixed, extra):
    # Only a formerly mixed group that becomes all-pass loses its contrast.
    lost = {g for g, status in mixed.items() if status.count(PASS) + extra[g] == 4}
    steps = {g[:2] for g in mixed}
    lost_steps = steps - {g[:2] for g in mixed if g not in lost}
    for lo, hi, expected in [(1, 48, (16, 86, 13, 67)), (17, 24, (3, 12, 2, 9))]:
        counts = tuple(
            sum(lo <= key[1] <= hi for key in keys) for keys in (lost, mixed, lost_steps, steps)
        )
        check(counts, expected, "loss of observed contrast")
        a, b, c, d = counts
        print(f"Steps {lo}-{hi}: {a}/{b} groups and {c}/{d} steps lose all observed contrast")
    count = sum(n for g, n in extra.items() if g[2] == 5207)
    sole = lost_steps - {g[:2] for g in mixed if g[2] != 5207}
    check((count, len(sole)), (16, 10), "training item 5207")
    print("Fixed answers only. These counts cannot predict the effects of retraining.")


def main():
    moved, mixed = training()
    table(moved, mixed)
    extra = reviews(mixed)
    fixed_answers(mixed, extra)


if __name__ == "__main__":
    main()
