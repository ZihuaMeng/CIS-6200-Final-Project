"""Regenerate only the binary-network states needed by Appendix D.

Adapted from the 2026-11-30 CPU run. The parameter order is W, b, v, c.
All floating point arrays use FP64. Each initialization is shared by one
conditional-mean trajectory and four independent stochastic trajectories.
"""

import math

import numpy as np
from scipy.special import expit

Q, INPUT, HIDDEN = 24, 8, 24
RATE, GROUP_SIZE = 0.5, 8
K = np.arange(GROUP_SIZE + 1)
GAIN = np.sqrt(K * (GROUP_SIZE - K)) / GROUP_SIZE
COUNTS = np.array([math.comb(GROUP_SIZE, int(k)) for k in K])


def h_exact(p):
    """Expected population standard deviation of eight binary rewards."""
    p = p[:, None]
    mass = COUNTS * p**K * (1 - p)**(GROUP_SIZE - K)
    return mass @ GAIN


def make_task(seed):
    features = np.random.default_rng(seed).normal(size=(Q, INPUT))
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError(f"Zero feature row at seed {seed}")
    features /= norms
    teacher = np.array([1.0, -1.0] * (INPUT // 2))
    teacher /= np.linalg.norm(teacher)
    projection = features @ teacher
    order = np.argsort(projection, kind="stable")
    if projection[order[Q // 2 - 1]] >= projection[order[Q // 2]]:
        raise ValueError(f"Ambiguous labels at seed {seed}")
    labels = np.ones(Q)
    labels[order[:Q // 2]] = -1
    return features, labels


def initial_parameters(seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(size=INPUT * HIDDEN), np.zeros(HIDDEN),
                           rng.normal(size=HIDDEN), np.zeros(1)])


def logits_jacobian(theta, task):
    features, labels = task
    end = INPUT * HIDDEN
    weights = theta[:end].reshape(INPUT, HIDDEN)
    bias = theta[end:end + HIDDEN]
    output_weights = theta[end + HIDDEN:-1]
    activation = np.tanh(features @ weights + bias)
    output = activation @ output_weights / math.sqrt(HIDDEN) + theta[-1]
    delta = (1 - activation * activation) * output_weights[None, :] / math.sqrt(HIDDEN)
    jacobian = np.concatenate([
        (features[:, :, None] * delta[:, None, :]).reshape(Q, end),
        delta, activation / math.sqrt(HIDDEN), np.ones((Q, 1)),
    ], axis=1)
    return labels * output, labels[:, None] * jacobian


def frozen_forecast(z_start, kernel):
    """Recompute expected coefficients at each of 25 predicted logit states."""
    z = z_start.copy()
    curve = [expit(z)]
    for _ in range(25):
        z += RATE * kernel @ (h_exact(expit(z)) / Q)
        curve.append(expit(z))
    return np.array(curve)


def train_path(item, task, initial, stream):
    """Return the subset of original trajectory records consumed by the replay."""
    rng = np.random.default_rng(np.random.SeedSequence(stream)) if stream else None
    theta = initial.copy()
    records = {}
    curve = []
    for step in range(101):
        z, jacobian = logits_jacobian(theta, task)
        p = expit(z)
        curve.append(p)
        if not all(np.isfinite(x).all() for x in (z, jacobian, theta)):
            raise FloatingPointError(f"Nonfinite state at {item['trajectory_id']} step {step}")
        if step in (50, 75, 100):
            records[f"state_{step:03d}.json"] = dict(
                step=step, theta=theta.copy(), z=z, p=p, jacobian=jacobian,
                kernel=jacobian @ jacobian.T,
            )
        if step == 75:
            predictions = {}
            for cadence, age in (("50", 50), ("25", 75)):
                kernel = records[f"state_{age:03d}.json"]["kernel"]
                predictions[cadence] = dict(kernel_step=age, curve=frozen_forecast(z, kernel))
            records["periodic_forecast_075.json"] = dict(
                trajectory_id=item["trajectory_id"], checkpoint=75,
                target_end=100, predictions=predictions,
            )
        if step == 100:
            break
        gain = h_exact(p) if rng is None else GAIN[rng.binomial(GROUP_SIZE, p)]
        direction = jacobian.T @ (gain / Q)
        theta += RATE * direction
    records["targets.json"] = dict(**item, sampling_seed_sequence_entropy=stream,
                                   probability_curve=curve)
    return records


def regenerated_paths():
    for stochastic in (False, True):
        for group in range(1, 33):
            seed = 2026112900 + group
            task = make_task(seed)
            for init in range(3):
                init_seed = 910000 + 3 * group + init
                initial = initial_parameters(init_seed)
                for rep in (range(4) if stochastic else [None]):
                    suffix = f"stoch{rep}" if stochastic else "mean"
                    stream = [620020261130, group, init, rep + 1] if stochastic else None
                    item = dict(group_index=group, task_seed=seed, init_index=init,
                                init_seed=init_seed, stochastic=stochastic, replicate=rep,
                                trajectory_id=f"g{group:02d}_i{init}_{suffix}")
                    records = train_path(item, task, initial, stream)
                    yield item, records.__getitem__
