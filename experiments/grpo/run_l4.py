"""Run or resume the three fixed trajectories, locking both forecasts at step 16."""
import argparse
from importlib.metadata import version
import math
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

# Environment used by the hosted launcher. Set these before importing Transformers.
os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false", TQDM_DISABLE="1",
                  HF_HUB_DISABLE_PROGRESS_BARS="1", USE_TF="0", USE_FLAX="0")

import google.colab  # noqa: F401  (requires a hosted Colab runtime)
import numpy as np
import torch
import model_core as core
import metrics
import report_hosted
import reward
from prepare_data import DATA_SHA, ROOT, check_scorer, load_verified

SRC = Path(__file__).resolve().parent
SEEDS = [2026121201, 2026121202, 2026121203]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj, replace=False):
    raw = (json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
    if not replace and path.exists():
        assert path.read_bytes() == raw, path.name
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(raw)
    tmp.replace(path)


def array(path, a):
    if path.exists():
        assert np.array_equal(a, np.load(path, allow_pickle=False)), path
        return
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as handle:
        np.save(handle, a, allow_pickle=False)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def status(phase, **info):
    msg = dict(phase=phase, unix=time.time(), **info)
    save(ROOT / 'status.json', msg, replace=True)
    print('STAGE', json.dumps(msg), flush=True)


def export(folder, tag):
    file = ROOT / f'{folder.name}_{tag}.zip'
    if not file.exists():
        tmp = file.with_suffix('.part')
        with ZipFile(tmp, 'w', ZIP_DEFLATED, compresslevel=2) as z:
            for item in sorted(folder.rglob('*')):
                if item.is_file() and item.suffix not in ('.tmp', '.partial'):
                    z.write(item, item.relative_to(folder))
        tmp.replace(file)
    receipt = dict(name=file.name, sha256=digest(file), size=file.stat().st_size)
    save(ROOT / (file.stem + '.receipt.json'), receipt)
    print('EXPORT', json.dumps(receipt), flush=True)


def verify_source():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    if not SRC.is_relative_to("/content") or torch.cuda.device_count() != 1:
        raise RuntimeError("Run in /content on one Colab L4")
    if torch.cuda.get_device_name() not in ("L4", "NVIDIA L4") or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This experiment requires an NVIDIA L4 with BF16")
    for line in (SRC / "requirements.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, expected = line.split("==")
            if version(name) != expected:
                raise RuntimeError(f"Install {name}=={expected}")
    if torch.__version__ != "2.14.1+cu130":
        print(f"Warning: torch {torch.__version__} differs from the recorded 2.14.1+cu130", flush=True)
    data = load_verified()
    check_scorer(data)
    paths = [*SRC.glob("*.py"), SRC / "panel.json", SRC / "requirements.txt"]
    save(ROOT / "manifest.json", {p.name: digest(p) for p in sorted(paths)})
    source = digest(ROOT / "manifest.json")
    for seed in SEEDS:
        run = ROOT / str(seed) / "run.json"
        if run.exists():
            info = read(run)
            if info["source"] != source or info["seed"] != seed:
                raise ValueError(f"Source or seed changed since starting {seed}")
            if (info["torch"], info["numpy"]) != (torch.__version__, np.__version__):
                raise ValueError(f"Use the same PyTorch and NumPy builds to resume {seed}")
    return data


def check_initial(model, weights):
    """Compare the prompt tokens and raw FP32 coordinates with all three original runs."""
    prompts = json.dumps(model.prompts, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(prompts).hexdigest() != "ac6c777d33c462be98d4a58b065131a39683821801257fab02d2416e2600e757":
        raise ValueError("Prompt tokens differ from the registered run")
    if hashlib.sha256(weights.tobytes()).hexdigest() != "70856aabf8c72ac5a2a1322f09484b5ae52d0f8bf076ed94209de4ea8b214e7b":
        raise ValueError("Initial adapter coordinates differ from the registered run")
    if model.eos != [151645, 151643] or model.pad != 151643:
        raise ValueError("Unexpected EOS or padding settings")


class Trial:
    def __init__(self, seed, model, data, deadline):
        self.seed = seed
        self.model = model
        self.train = data['train']
        self.test = data['heldout']
        self.folder = ROOT / str(seed)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.deadline = deadline
        data_file = self.folder / 'data.json'
        if not data_file.exists():
            shutil.copyfile(ROOT / 'data.json', data_file)
        assert digest(data_file) == digest(ROOT / 'data.json') == DATA_SHA
        core.RNG_ROOT = f'cis6200-final-dec12|seed-{seed}'
        save(self.folder / 'run.json', dict(seed=seed, source=digest(ROOT / 'manifest.json'),
             training_ids=[r['id'] for r in self.train], test_ids=[r['id'] for r in self.test],
             model=model.metadata(), numpy=np.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
             learning_rate=.02, group_size=4, train_batch=4))
        self.all_seeds = set()

    def restore(self, step):
        if step:
            expected = read(self.folder / "training" / f"{step}.json")["sha256"]
            if expected != digest(self.folder / f"theta{step}.npy"):
                raise ValueError(f"Damaged adapter checkpoint at step {step}")
        vec = np.load(self.folder / f'theta{step}.npy', allow_pickle=False)
        start = 0
        self.model.model.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p in self.model.params:
                part = vec[start:start + p.numel()].reshape(tuple(p.shape))
                p.copy_(torch.from_numpy(part).to(p.device))
                start += p.numel()
        assert start == vec.size and np.array_equal(self.model.vector(), vec)

    def batch(self, row, phase, step, b):
        if time.time() > self.deadline:
            raise TimeoutError('Requested wall time reached between batches')
        size = 4 if phase == 'train' else 8
        assert row['source_split'] == ('train' if phase in ('train', 'seen') else 'test')
        qid = row['id']
        path = self.folder / 'rollouts' / f'{phase}_{step}_{qid}_{b}.json'
        seed = core.stream_seed(phase, step, qid, b)
        assert seed not in self.all_seeds
        self.all_seeds.add(seed)
        if not path.exists():
            records, cost = self.model.sample(row, phase, step, b, size)
            save(path, dict(records=records, cost=cost))
        records = read(path)['records']
        assert len(records) == size
        for i, r in enumerate(records):
            assert (r['id'], r['seed'], r['phase'], r['step'], r['block_id'], r['sample']) == (qid, seed, phase, step, b, i)
            assert reward.score(row, r['text'], truncated=r['truncated']) == r['score']
        return records

    def train_until(self, first, last):
        for step in range(first, last + 1):
            status('train', seed=self.seed, step=step)
            path = self.folder / 'training' / f'{step}.json'
            if path.exists():
                self.restore(step)
                continue
            start = 4 * ((step - 1) % 8)
            rows = self.train[start:start + 4]
            groups = [(row, self.batch(row, 'train', step, 0)) for row in rows]
            report = self.model.update(groups)
            self.model.model.zero_grad(set_to_none=True)
            vec = self.model.vector()
            assert np.isfinite(vec).all()
            checkpoint = self.folder / f'theta{step}.npy'
            array(checkpoint, vec)
            save(path, dict(**report, step=step, sha256=digest(checkpoint)))

    def snapshot(self):
        return (self.model.vector(), torch.cuda.get_rng_state(), torch.get_rng_state())

    def unchanged(self, before):
        after = self.snapshot()
        assert np.array_equal(before[0], after[0])
        assert torch.equal(before[1], after[1]) and torch.equal(before[2], after[2])
        assert all(p.grad is None for p in self.model.params)

    def evaluate(self, step):
        before = self.snapshot()
        for role, rows, n in [('seen', self.train, 16), ('state', self.test, 16 if step == 0 else 128)]:
            wins = []
            for j, row in enumerate(rows):
                status(role, seed=self.seed, step=step, question=j + 1, total=len(rows))
                packets = [self.batch(row, role, step, b) for b in range(n // 8)]
                wins.append(sum(r['score']['reward'] for packet in packets for r in packet))
            save(self.folder / f'{role}{step}.json', dict(ids=[r['id'] for r in rows], n=n, wins=wins))
        self.unchanged(before)
        return wins

    def probes(self, step):
        before = self.snapshot()
        vectors, counts = [], []
        for j, row in enumerate(self.test):
            status('probe', seed=self.seed, step=step, question=j + 1, total=len(self.test))
            items, successes = [], []
            for b in range(4):
                records = self.batch(row, 'probe', step, b)
                path = self.folder / 'blocks' / f'{step}_{j}_{b}.npy'
                path.parent.mkdir(exist_ok=True)
                if not path.with_suffix('.json').exists():
                    g, cost = self.model.probe(row, records)
                    array(path, g)
                    save(path.with_suffix('.json'), dict(**cost, sha256=digest(path)))
                assert digest(path) == read(path.with_suffix('.json'))['sha256']
                items.append(np.load(path, allow_pickle=False))
                successes.append(sum(r['score']['reward'] for r in records))
            vectors.append(items)
            counts.append(successes)
        self.unchanged(before)
        grad = np.asarray(vectors)
        array(self.folder / f'g{step}.npy', grad)
        save(self.folder / f'probe{step}.json', counts)
        return grad, counts

    def run(self, target, initial):
        folder = self.folder
        if target == 24:
            array(folder / 'theta0.npy', initial)
            self.restore(0)
            if not (folder / 'commit.json').exists():
                assert not (folder / 'theta17.npy').exists()
                assert not list((folder / 'rollouts').glob('state_24_*'))
                assert not list((folder / 'rollouts').glob('state_48_*'))
                self.evaluate(0)
                self.train_until(1, 8)
                old, ow = self.probes(8)
                export(folder, 'early')
                self.train_until(9, 16)
                new, nw = self.probes(16)
                anchor = self.evaluate(16)
                d = self.model.vector().astype(float) - np.load(folder / 'theta8.npy').astype(float)
                files = {}
                for h in [8, 32]:
                    f = metrics.freeze_predictions(old, new, d, anchor, h, nw, ow)
                    f['question_ids'] = [r['id'] for r in self.test]
                    path = folder / f'forecast{h}.json'
                    save(path, f)
                    files[path.name] = digest(path)
                assert not (folder / 'theta17.npy').exists()
                save(folder / 'commit.json', dict(seed=self.seed, forecasts=files, unix=time.time(),
                    origin=16, updates_after_origin=0, endpoint_answers=0,
                    invariant_weights_rng_and_clean_grads=True))
                export(folder, 'frozen')
        else:
            assert (folder / 'complete24.json').exists()
        commit = read(folder / 'commit.json')
        assert set(commit['forecasts']) == {'forecast8.json', 'forecast32.json'}
        assert all(digest(folder / f) == v for f, v in commit['forecasts'].items())
        start = 16 if target == 24 else 24
        self.restore(start)
        self.train_until(start + 1, target)
        self.evaluate(target)
        assert all(digest(folder / f) == v for f, v in commit['forecasts'].items())
        status('analysis', seed=self.seed, step=target)
        report_hosted.analyze(folder, target)
        if not (folder / f'complete{target}.json').exists():
            save(folder / f'complete{target}.json', dict(seed=self.seed, target=target, unix=time.time(),
                 score_sha=digest(folder / f'score{target}.json'), commit_sha=digest(folder / 'commit.json')))
        export(folder, f'step{target}')
        status('complete', seed=self.seed, step=target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", required=True,
                        choices=[f"{s}_{t}" for s in SEEDS for t in (24, 48)],
                        help="Ordered seed_endpoint pairs. A run to 48 continues from 24.")
    parser.add_argument("--hours", type=float, required=True,
                        help="Wall-clock budget for this invocation, checked between batches.")
    args = parser.parse_args()
    if not math.isfinite(args.hours) or args.hours <= 0:
        parser.error("--hours must be positive and finite")
    deadline = time.time() + args.hours * 3600
    tasks = [tuple(map(int, task.split("_"))) for task in args.tasks]
    for index, (seed, target) in enumerate(tasks):
        if target == 48 and (seed, 24) not in tasks[:index]:
            if not (ROOT / str(seed) / "complete24.json").exists():
                parser.error(f"Restore or run {seed}_24 before {seed}_48")
    data = verify_source()
    status("load_model", tasks=args.tasks, deadline=deadline)
    model = core.Policy(data["train"] + data["heldout"])
    initial = model.vector()
    check_initial(model, initial)
    for seed, target in tasks:
        trial = Trial(seed, model, data, deadline)
        try:
            trial.run(target, initial)
        except Exception:
            traceback.print_exc()
            export(trial.folder, "partial_" + str(int(time.time())))
            raise
        complete = [ROOT / str(s) for s in SEEDS if (ROOT / str(s) / f"complete{target}.json").exists()]
        combined = ROOT / f"aggregate_{target}_{len(complete)}.json"
        report_hosted.combine(complete, target, combined)
        print("COMBINED", combined.name, digest(combined), flush=True)
    status("done", tasks=args.tasks)


if __name__ == "__main__":
    main()
