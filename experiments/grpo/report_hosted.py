"""Colab endpoint reports. This module never trains, samples, or tunes a forecast."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import metrics
from prepare_data import DATA_SHA


FLAGGED = "gsm8k_test_824"
BLIND_SALT = "cis6200-blind-dec12-v1"


def _load(path):
    return json.loads(path.read_bytes())


def _write(path, payload):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
    tmp.replace(path)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _summary(counts):
    n = counts.total()
    wins = counts["correct"]
    caps = counts["length_cap"]
    wrong = counts["wrong_value"]
    return dict(answers=n, wins=wins, pass_rate=wins / n, caps=caps, cap_rate=caps / n,
                wrong_numeric=wrong, other_failures=n - wins - caps - wrong,
                status_counts=dict(counts))


class _Readout:
    """Recheck each complete block against its expected slot and frozen verifier."""

    def __init__(self, root, rows):
        self.root = root
        self.rows = {row["id"]: row for row in rows}
        self.streams = set()
        self.phases = defaultdict(Counter)
        self.costs = defaultdict(Counter)
        self.blind = {}

    def block(self, phase, step, qid, index):
        import reward

        path = self.root / "rollouts" / f"{phase}_{step}_{qid}_{index}.json"
        payload = _load(path)
        records = payload["records"]
        size = 4 if phase == "train" else 8
        _require(len(records) == size, f"Incomplete block {path}")
        stream = records[0]["seed"]
        _require(stream not in self.streams, f"Reused rollout stream {path}")
        self.streams.add(stream)
        counts = Counter()
        row = self.rows[qid]
        for i, record in enumerate(records):
            expected = (phase, step, qid, index, i, stream)
            got = tuple(record[key] for key in ("phase", "step", "id", "block_id", "sample", "seed"))
            _require(got == expected, f"Rollout index mismatch {path}")
            grade = reward.score(row, record["text"], truncated=record["truncated"])
            _require(grade == record["score"], f"Score mismatch {path}")
            _require((grade["status"] == "correct") == bool(grade["reward"]), "Score/status mismatch")
            _require((grade["status"] == "length_cap") == record["truncated"], "Capping mismatch")
            counts[grade["status"]] += 1
            if phase == "state" and step in (16, 24) and index == 0 and i < 2:
                tag = f"{BLIND_SALT}|{self.root.name}|{step}|{qid}|{i}"
                blind_id = hashlib.sha256(tag.encode()).hexdigest()[:24]
                self.blind[blind_id] = (
                    {"id": blind_id, "question": row["question"], "response": record["text"]},
                    {"id": blind_id, "training_seed": self.root.name, "question_id": qid,
                     "step": step, "block": 0, "sample": i, "gold": row["answer"],
                     "frozen_score": grade, "truncated": record["truncated"]},
                )
        self.phases[phase].update(counts)
        for key, value in payload["cost"].items():
            if key in ("generated_tokens", "generation_seconds", "padded_decode_token_positions",
                       "backward_calls", "backward_seconds", "padded_teacher_token_positions"):
                self.costs[phase][key] += value
        return counts

    def evaluation(self, ids, phase, step, blocks):
        panel = Counter()
        by_id = {}
        for qid in ids:
            counts = Counter()
            for block in range(blocks):
                counts.update(self.block(phase, step, qid, block))
            by_id[qid] = _summary(counts)
            panel.update(counts)
        return dict(**_summary(panel), questions=len(ids), by_id=by_id)

    def blind_export(self):
        _require(len(self.blind) == 96, "Expected 24 questions × two checkpoints × two draws")
        order = sorted(self.blind)
        _write(self.root / "blind24.json", [self.blind[key][0] for key in order])
        _write(self.root / "blind24_key.json", [self.blind[key][1] for key in order])


def _overfit(reader, train_ids, test_ids, target):
    series = {}
    for step in (0, 16, 24, 48):
        if step > target:
            break
        seen = reader.evaluation(train_ids, "seen", step, 2)
        heldout = reader.evaluation(test_ids, "state", step, 2 if step == 0 else 16)
        result = {"train_eval": seen, "heldout": heldout}
        series[str(step)] = result
        for side in ("train_eval", "heldout"):
            values, base = result[side], series["0"][side]
            for key in ("pass_rate", "cap_rate"):
                values[key + "_change_pp"] = 100 * (values[key] - base[key])
        result["train_minus_heldout_gain_pp"] = seen["pass_rate_change_pp"] - heldout["pass_rate_change_pp"]
        result["train_minus_heldout_level_pp"] = 100 * (seen["pass_rate"] - heldout["pass_rate"])
    return series


def _training(reader, train_ids, target):
    rows = []
    for step in range(1, target + 1):
        update = _load(reader.root / "training" / f"{step}.json")
        start = ((step - 1) % 8) * 4
        ids = train_ids[start:start + 4]
        _require([g["id"] for g in update["groups"]] == ids, f"Train split/order mismatch at {step}")
        counts = Counter()
        mixed = 0
        for group in update["groups"]:
            by_question = reader.block("train", step, group["id"], 0)
            wins = by_question["correct"]
            _require(wins == group["correct"], f"Train group score changed at {step}")
            counts.update(by_question)
            mixed += int(0 < wins < 4)
        move = float(update["measured_adapter_displacement"])
        _require(math.isfinite(move) and move >= 0, "Invalid adapter displacement")
        _require(mixed > 0 or move == 0, "All-constant update moved the adapter")
        rows.append(dict(step=step, mixed_groups=mixed, displacement=move, **_summary(counts)))
    return dict(steps=rows, nonzero_steps=sum(r["displacement"] > 0 for r in rows),
                nonzero_steps_after_origin=sum(r["displacement"] > 0 for r in rows[16:]),
                nonzero_steps_8_to_16=sum(r["displacement"] > 0 for r in rows[8:16]))


def _direction(past, actual):
    past_norm, actual_norm = float(np.linalg.norm(past)), float(np.linalg.norm(actual))
    cosine = angle = None
    if past_norm > 0 and actual_norm > 0:
        cosine = float(np.clip(np.dot(past, actual) / (past_norm * actual_norm), -1, 1))
        angle = math.degrees(math.acos(cosine))
    return dict(past_norm=past_norm, actual_norm=actual_norm, cosine=cosine, angle_degrees=angle)


def _sensitivity(forecasts, outcomes):
    """Drop the single prefixed near-copy flag only in this diagnostic; recenter."""
    subsets, counts = [], []
    for f, y in zip(forecasts, outcomes):
        ids = f["question_ids"]
        keep = [i for i, qid in enumerate(ids) if qid != FLAGGED]
        _require(len(keep) == 23, "Expected exactly one flagged question")
        predictions = {
            label: {m: [p[i] for i in keep] for m, p in methods.items()}
            for label, methods in f["predictions"].items()
        }
        subsets.append(dict(origin=16, target=f["target"], horizon=f["horizon"], kind=f["kind"],
                            question_ids=[ids[i] for i in keep], predictions=predictions,
                            state_wins=[f["state_wins"][i] for i in keep]))
        counts.append([y[i] for i in keep])
    result = metrics.aggregate(subsets, counts)
    return dict(omitted=FLAGGED, questions=23, primary=result["primary"],
                methods=result["methods"], paired=result["paired"],
                question_bootstrap=result["question_bootstrap"])


def _origin_replay(root, forecast, reader, ids, state16, past):
    wins = {}
    for step in (8, 16):
        wins[step] = [[reader.block("probe", step, qid, b)["correct"] for b in range(4)]
                      for qid in ids]
    g8, g16 = (np.load(root / f"g{step}.npy", allow_pickle=False) for step in (8, 16))
    for step, gradients in ((8, g8), (16, g16)):
        for i in range(len(ids)):
            for b in range(4):
                blob = root / "blocks" / f"{step}_{i}_{b}.npy"
                meta = _load(blob.with_suffix(".json"))
                _require(_sha(blob) == meta["sha256"] and meta["success_count"] == wins[step][i][b]
                         and np.array_equal(np.load(blob, allow_pickle=False), gradients[i, b]),
                         "Mismatch between an exported probe block and the forecast gradients")
                for field in ("backward_seconds", "backward_calls", "padded_teacher_token_positions"):
                    reader.costs["probe"][field] += meta[field]
    check = metrics.freeze_predictions(g8, g16, past, state16, forecast["horizon"], wins[16], wins[8])
    _require(state16 == forecast["state_wins"], "Anchor counts differ from commitment")
    _require(wins[16] == forecast["probe_wins16"], "Late probe counts differ from commitment")
    if forecast.get("probe_wins8") is not None:
        _require(wins[8] == forecast["probe_wins8"], "Early probe counts differ from commitment")
    maximum = max(float(np.max(np.abs(np.asarray(check["predictions"][s][m])
                                      - forecast["predictions"][s][m])))
                  for s in metrics.SETS for m in metrics.METHODS)
    _require(maximum < 1e-8, "Could not reproduce committed predictions")
    return g8, g16, maximum


def analyze(seed_dir, target):
    """Audit, evaluate the locked forecast and write independent hindsight diagnostics."""
    root = Path(seed_dir)
    _require(target in (24, 48), "Unexpected endpoint")
    data = _load(root / "data.json")
    # Verify the canonical encoding used by the original input package.
    canonical = (json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    _require(hashlib.sha256(canonical).hexdigest() == DATA_SHA, "Panel changed")
    train_ids = [r["id"] for r in data["train"]]
    test_ids = [r["id"] for r in data["heldout"]]
    forecast_path = root / f"forecast{target - 16}.json"
    forecast = _load(forecast_path)
    _require(forecast["question_ids"] == test_ids and forecast["kind"] == "prospective"
             and forecast["target"] == target and forecast["horizon"] == target - 16,
             "Unexpected forecast timing, input order or kind")
    reader = _Readout(root, data["train"] + data["heldout"])
    overfit = _overfit(reader, train_ids, test_ids, target)
    training = _training(reader, train_ids, target)
    theta8, theta16, theta_end = (np.load(root / f"theta{step}.npy", allow_pickle=False).astype(float)
                                 for step in (8, 16, target))
    past, realized = theta16 - theta8, theta_end - theta16
    state16 = [overfit["16"]["heldout"]["by_id"][qid]["wins"] for qid in test_ids]
    outcome = [overfit[str(target)]["heldout"]["by_id"][qid]["wins"] for qid in test_ids]
    g8, g16, replay_error = _origin_replay(root, forecast, reader, test_ids, state16, past)
    score = metrics.score(forecast, outcome)
    score["question_ids"] = test_ids
    score["training_seed"] = root.name
    score["near_copy_sensitivity"] = _sensitivity([forecast], [outcome])
    post = metrics.hindsight(g8, g16, realized, forecast, outcome)
    post["forecasts"]["question_ids"] = test_ids
    post["direction"] = _direction(past, realized)
    if target == 24:
        reader.blind_export()
    phase_totals = {k: _summary(v) for k, v in reader.phases.items()}
    total = sum(info["answers"] for info in phase_totals.values())
    _require(total == (9984 if target == 24 else 13952), "Unexpected answer total")
    audit = dict(target=target, training_seed=root.name, forecast_sha256=_sha(forecast_path),
                 max_replayed_probability_error=replay_error, streams_verified=len(reader.streams),
                 answers=total, by_phase=phase_totals, recorded_cost_fields=dict(reader.costs),
                 training=training, overfitting=overfit, displacement=post["direction"],
                 mixed_probes=forecast["mixed_probes"], projected=forecast["projection_diagnostics_past_eight_steps"],
                 flagged_item=dict(id=FLAGGED, step16_wins=state16[test_ids.index(FLAGGED)],
                                   endpoint_wins=outcome[test_ids.index(FLAGGED)]),
                 seed_streams=sorted(reader.streams))
    _write(root / f"score{target}.json", score)
    _write(root / f"hindsight{target}.json", post)
    _write(root / f"audit{target}.json", audit)
    return score


def combine(seed_dirs, target, out_json_path):
    """Combine existing seed reports on a single horizon, preserving paired panels."""
    roots = [Path(p) for p in seed_dirs]
    _require(target in (24, 48) and roots and len({p.name for p in roots}) == len(roots),
             "Need distinct seed directories and one valid target")
    forecasts, outcomes, posts, seed_results = [], [], [], {}
    streams = set()
    for root in roots:
        path = root / f"forecast{target - 16}.json"
        forecast = _load(path)
        score = _load(root / f"score{target}.json")
        audit = _load(root / f"audit{target}.json")
        post = _load(root / f"hindsight{target}.json")
        _require(_sha(path) == audit["forecast_sha256"] and score["question_ids"] == forecast["question_ids"],
                 "Score audit does not match forecast")
        _require(streams.isdisjoint(audit["seed_streams"]), "Seed streams overlap across trajectories")
        streams.update(audit["seed_streams"])
        forecasts.append(forecast)
        outcomes.append(score["endpoint_wins"])
        posts.append(post["forecasts"])
        seed_results[root.name] = dict(
            primary=score["primary"], methods=score["methods"], direction=post["direction"],
            effective_steps=audit["training"]["nonzero_steps"],
            effective_steps_after_origin=audit["training"]["nonzero_steps_after_origin"],
            sets={label: score["sets"][label]["primary"] for label in metrics.SETS},
            overfit_gap_pp={t: row["train_minus_heldout_gain_pp"] for t, row in audit["overfitting"].items()},
        )
    result = metrics.aggregate(forecasts, outcomes)
    result.update(by_seed=seed_results, question_ids=forecasts[0]["question_ids"],
                  near_copy_sensitivity=_sensitivity(forecasts, outcomes),
                  hindsight_only=metrics.aggregate(posts, outcomes))
    _write(Path(out_json_path), result)
    return result
