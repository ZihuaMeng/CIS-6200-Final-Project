"""Rebuild the three archival GRPO diagrams at final printed size.
Run with matplotlib 3.10.8 and NumPy. All inputs are pre-existing records.
Coordinates use typographic points. No sampling, training, or statistical fitting.
"""

from pathlib import Path
import csv, json, math
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, Rectangle, Polygon, FancyArrowPatch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
OUT = ROOT / "build" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
PREV = ROOT / "build" / "figures"
PREV.mkdir(exist_ok=True)


def rows(f):
    with (D / f).open() as stream:
        return list(csv.DictReader(stream))


def family(*names):
    return next(f for f in names if any(t.name == f for t in fm.fontManager.ttflist))


SERIF = family("Times New Roman", "Liberation Serif", "DejaVu Serif")
F = SERIF
print("Figure typeface:", F)
mpl.rcParams.update(
    {
        "font.family": F,
        "font.size": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
        "legend.frameon": False,
        "savefig.pad_inches": 0,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "svg.hashsalt": "paper-grpo-cis6200",
    }
)
W = 396
INK = "#000000"
PAPER = "#FFFFFF"
ACC = "#133B7C"
EARLY, CURRENT = INK, ACC
mpl.rcParams.update({"mathtext.fontset": "stix"})


def title(x, y, s, sz=10.7, a="left"):
    return ax.text(
        x,
        y,
        s,
        ha=a,
        va="center",
        fontfamily=SERIF,
        fontsize=sz,
        fontweight="bold",
        color=INK,
        zorder=5,
    )


def begin(h):
    global fig, ax, H
    H = h
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=144)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    ax.axis("off")


def text(x, y, s, sz=9, b=False, c=INK, a="left", z=5, rot=0):
    return ax.text(
        x,
        y,
        s,
        ha=a,
        va="center",
        fontsize=sz,
        fontweight="bold" if b else "normal",
        color=c,
        rotation=rot,
        clip_on=False,
        zorder=z,
        linespacing=1.10,
    )


def line(x, y, v, w, c=INK, lw=0.75, ls="-", z=1, cap="butt"):
    ax.add_line(
        Line2D([x, v], [y, w], color=c, linewidth=lw, linestyle=ls, zorder=z, solid_capstyle=cap)
    )


def arrow(x, y, v, w, c=INK, lw=0.85, scale=8):
    ax.add_patch(
        FancyArrowPatch(
            (x, y),
            (v, w),
            arrowstyle="-|>",
            mutation_scale=scale,
            facecolor=c,
            edgecolor=c,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
            zorder=2,
        )
    )


def box(x, y, sx, sy, fc=PAPER, ec=INK, lw=0.75, z=3):
    ax.add_patch(Rectangle((x, y), sx, sy, facecolor=fc, edgecolor=ec, lw=lw, zorder=z))


def dot(x, y, r=2.6, fc=INK, ec=INK, lw=0.75, z=4):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z))


def square(x, y, side):
    box(x - side / 2, y - side / 2, side, side, ACC, ACC, 0.35, 5)


def diamond(x, y, r=3.5, c=INK):
    ax.add_patch(
        Polygon(
            [(x - r, y), (x, y - r), (x + r, y), (x, y + r)],
            closed=True,
            fc=c,
            ec=c,
            lw=0.45,
            zorder=5,
        )
    )


def fmt(v, n=2, sign=True):
    return format(v, ("+" if sign else "") + "." + str(n) + "f").replace("-", "−")


def save(base):
    fig.savefig(
        OUT / (base + ".pdf"), metadata={"Title": base, "CreationDate": None, "ModDate": None}
    )
    fig.savefig(PREV / (base + ".png"), dpi=300)
    fig.savefig(PREV / (base + ".svg"), metadata={"Date": None})
    plt.close(fig)


def spread(values, spacing):
    """Compute offsets perpendicular to the data axis. Preserve the measured coordinate."""
    offsets = np.zeros(len(values))
    used = []
    for i in np.argsort(values, kind="stable"):
        y = values[i]
        near = [(x, v) for x, v in used if abs(v - y) < spacing]
        cand = [0.0]
        for x, v in near:
            t = math.sqrt(max(0, spacing**2 - (v - y) ** 2)) + 0.0001
            cand.extend([x - t, x + t])
        for x in sorted(cand, key=lambda u: (abs(u), u)):
            if all(math.hypot(x - w, y - v) >= spacing - 1e-6 for w, v in near):
                used.append((x, y))
                offsets[i] = x
                break
        else:
            raise ValueError("could not place an observation")
    return offsets


def cap(x, y, mx, c=INK, lw=0.92):
    line(x, y, mx, y, c, lw)
    for q in [x, mx]:
        line(q, y - 2, q, y + 2, c, lw)


def mechanism():
    ex = json.loads((D / "example.json").read_text())
    assert ex["question"] == "gsm8k_test_1021" and ex["forecast_commit"]["endpoint_answers"] == 0
    a = (ex["anchor_wins"] + 0.5) / (ex["anchor_n"] + 1)
    assert abs(a - ex["anchor"]) < 1e-12 and ex["anchor_wins"] == 108
    begin(119)
    title(0, 6, "(a)  Estimate the pass rate shift per batch", 10.4)
    title(239, 6, "(b)  Forecast from step 16", 10.4)
    # Weight movement is observed once. No future answers enter either estimate.
    text(0, 23, "Step 8", 9.45, True)
    text(227, 23, "Step 16", 9.45, True, a="right")
    arrow(30, 23, 192, 23, INK, 0.86, 7.2)
    text(112, 17.8, "GRPO on other questions", 8.75, a="center")
    text(112, 30.3, r"Weight change  $d = \theta_{16}-\theta_8$", 9.05, a="center")
    text(239, 21, "Start (%) + (steps ahead / 8) × mean shift", 8.88)
    dot(41, 45, 1.93)
    text(46, 45, "Pass", 8.8)
    dot(66, 45, 1.93, PAPER)
    text(71, 45, "Fail", 8.8)
    text(144, 45, r"Shift  $100\,\widehat g^{\top} d$  (pp)", 9.3, a="center")
    text(212, 45, "Mean", 9.05, a="center")
    line(144, 53, 144, 117, INK, 0.52)
    x0 = 250
    x1 = 276
    x2 = 354
    base = 78.5
    line(x0, base, x2, base, INK, 0.52, (0, (3, 2)))
    text(319, base - 6.1, "Hold (no change)", 8.65, a="center")
    for j, (mt, y, c) in enumerate([("Early", 65, EARLY), ("Current", 102, CURRENT)]):
        g = ex["methods"][mt]
        assert g["step"] == 8 * (j + 1) and [sum(u) for u in g["rewards"]] == [7, 6]
        text(0.1, y - 5.4, mt, 10.3, True, c)
        text(0.1, y + 6.0, "Step " + str(g["step"]), 8.7)
        for block, proj, ty in zip(g["rewards"], g["block_dots"], [y - 7, y + 7]):
            for ix, reward in enumerate(block):
                dot(41 + 5.1 * ix, ty, 1.90, INK if reward else PAPER, INK, 0.72)
            text(87, ty, f"{sum(block)}/8", 8.6, a="center")
            dx = proj * 100 * 28.2
            box(min(144, 144 + dx), ty - 3.65, abs(dx), 7.3, c, c, 0.12)
            text(
                144 + dx + np.sign(dx) * 2.65,
                ty,
                fmt(100 * proj, 3),
                8.8,
                False,
                INK,
                "left" if proj > 0 else "right",
            )
        avg = np.mean(g["block_dots"])
        assert abs(avg - g["change"]) < 1e-12
        for t in [24, 48]:
            assert abs(g["forecasts"][str(t)] - a - avg * (t - 16) / 8) < 1e-12
        for o in (-7, 7):
            line(188.8, y + o, 194, y, c, 0.8)
        text(212, y, fmt(100 * avg, 3), 9.7, True, c, "center")
        Y = lambda t: base - 2380 * (g["forecasts"][str(t)] - a)
        line(x0, base, x2, Y(48), c, 1.18, "-" if not j else (0, (4, 1.6)))
        for t, x in [(24, x1), (48, x2)]:
            dot(x, Y(t), 2.36, c if j else PAPER, c, 1.05)
            v = f"{100 * g['forecasts'][str(t)]:.2f}%"
            if t == 24:
                text(x + 4, Y(t) + (-11.9 if not j else 10.8), v, 9.45, True, c, "center")
            else:
                text(395, Y(t), v, 10.3, True, c, "right")
                text(378, Y(t) + (10.9 if not j else -10.9), mt, 9.1, False, c, "center")
    diamond(x0, base, 2.8)
    text(x0 - 2, base - 10.8, f"{100 * a:.2f}%", 9.2, True, INK, "center")
    for x, lab in [(x0, "16"), (x1, "24"), (x2, "48")]:
        line(x, 106, x, 109, INK, 0.58)
        text(x, 114.3, lab, 8.9, a="center")
    line(x0, 106, x2, 106, INK, 0.58)
    text(315, 114.3, "Training step", 8.7, a="center")
    save("fig1_design")


def budget():
    begin(187.5)
    raw = rows("group_metrics.csv")
    archived = json.loads((D / "contrasts.json").read_text())
    old = {r["method"]: r for r in rows("figure1_budget.csv")}

    def get(m):
        rs = sorted(
            [r for r in raw if r["stratum"] == "sampled" and r["method"] == m],
            key=lambda v: int(v["group"]),
        )
        assert [int(r["group"]) for r in rs] == list(range(1, 33))
        vals = np.array(
            [
                [
                    float(r[k])
                    for k in (
                        "mean_forecast_cmse_pp2",
                        "centered_probe_variance_pp2",
                        "expected_cmse_pp2",
                    )
                ]
                for r in rs
            ]
        )
        assert max(abs(vals[:, 0] + vals[:, 1] - vals[:, 2])) < 1e-11
        if m in old:
            assert np.allclose(
                vals.mean(axis=0),
                [
                    float(old[m][k])
                    for k in ("loss_of_mean_pp2", "probe_variance_pp2", "expected_loss_pp2")
                ],
                atol=1e-10,
                rtol=0,
            )
        return vals

    title(0, 6, "(a)  Which forecast has lower error?")
    title(203, 6, "(b)  Sources of forecast error")
    text(0, 21, "Probes", 9.1)
    text(0, 31, "Early / Current", 8.4)
    text(102, 26, "Gap by group", 9.1, a="center")
    text(172.8, 21, "Current", 9, a="center")
    text(172.8, 31, "wins", 8.8, a="center")
    X = lambda v: 99.5 + 6.58 * v
    line(X(0), 39, X(0), 152, INK, 0.62, (0, (2.3, 2)))
    for i, (m, n, name, yp) in enumerate(
        [
            ("old_exact", "new_exact", "Exact", 49),
            ("old8", "new8", "8 / 8", 77),
            ("old16", "new16", "16 / 16", 109.4),
            ("old16", "new8", "16 / 8", 137),
        ]
    ):
        gap = get(m)[:, 2] - get(n)[:, 2]
        a = archived[m + "_minus_" + n]
        avg, lo, hi = [a[x] for x in ("mean", "lo", "hi")]
        wins = int((gap > 0).sum())
        assert (
            abs(avg - gap.mean()) < 1e-11
            and wins == a["positive_groups"]
            and len(gap) == a["groups"]
        )
        assert (
            abs(hi - avg - 2.0395134463964077 * gap.std(ddof=1) / math.sqrt(32)) < 1e-9
            and abs(lo + hi - 2 * avg) < 1e-11
        )
        text(2, yp, name, 9.65, i >= 2, INK)
        text(172, yp, str(wins) + "/32", 9.65, i >= 2, INK, "center")
        xx = X(gap)
        offsets = spread(xx, 2.34)
        for x, offset in zip(xx, offsets):
            dot(x, yp - 5.25 + offset, 0.98, INK, PAPER, 0.08)
        cap(X(lo), yp + 8, X(hi), ACC, 1.12)
        diamond(X(avg), yp + 8, 1.58, ACC)
        text(
            [127, 109, 121, 69][i],
            yp + 8,
            fmt(avg),
            9.1,
            True,
            ACC,
            "right" if i == 3 or i == 0 else "left",
        )
    line(0, 92.5, 188, 92.5, INK, 0.41)
    line(X(-8), 153, X(8), 153, INK, 0.62)
    for k in [-8, -4, 0, 4, 8]:
        x = X(k)
        line(x, 153, x, 156, INK, 0.64)
        text(x, 163, str(k).replace("-", "−"), 8.8, a="center")
    text(96, 179, "Early loss − Current loss (pp²)", 9.6, False, INK, "center")
    box(204, 18, 9, 6.6, PAPER, INK, 0.68)
    text(217, 21.3, "Loss of mean forecast", 8.85)
    box(304, 18, 9, 6.6, ACC, ACC, 0.6)
    text(317, 21.3, "Probe variance", 8.85)
    bx = 258
    unit = 5.32
    hold = get("hold").mean(axis=0)[2]
    ref = bx + hold * unit
    text(ref, 37, "Hold " + fmt(hold, 2, False), 9.15, True, a="center")
    text(394, 37, "Total", 9.05, True, a="right")
    line(ref, 43, ref, 152, INK, 0.82, (0, (2.45, 1.6)))
    for m, name, y in [
        ("old_exact", "Early exact", 54),
        ("new_exact", "Current exact", 68),
        ("old16", "Early 16", 90),
        ("new16", "Current 16", 104),
        ("old8", "Early 8", 126),
        ("new8", "Current 8", 140),
    ]:
        v, noise, tot = get(m).mean(axis=0)
        text(bx - 5, y, name, 9.0, a="right")
        box(bx, y - 5.16, v * unit, 10.32, PAPER, INK, 0.65)
        if noise > 0:
            text(bx + 0.5 * unit * v, y, f"{v:.2f}", 8.85, False, INK, "center", 6)
            box(bx + v * unit, y - 5.16, noise * unit, 10.32, ACC, ACC, 0.64)
            text(bx + unit * (v + noise * 0.5), y, f"{noise:.2f}", 8.82, False, PAPER, "center", 6)
        line(bx + tot * unit + 2, y, 370, y, INK, 0.39, (0, (0.9, 2.1)))
        text(394, y, f"{tot:.2f}", 9.45, True, INK, "right")
    line(bx, 46, bx, 153, INK, 0.55)
    line(bx, 153, bx + 20 * unit, 153, INK, 0.62)
    for k in [0, 5, 10, 15, 20]:
        u = bx + k * unit
        line(u, 153, u, 156, INK, 0.62)
        text(u, 163, str(k), 8.8, a="center")
    text(304, 179, "Expected centered MSE (pp²)", 9.6, a="center")
    delta = get("new8") - get("new16")
    assert np.all(delta[:, 1] > 0)
    assert [fmt(v) for v in delta.mean(axis=0)] == ["−0.14", "+5.56", "+5.42"]
    save("fig2_budget")


def stability():
    begin(169.5)
    byset = rows("by_set.csv")
    pairs = rows("paired_new.csv")
    loo = rows("loo_all.csv")
    title(0, 6, "(a)  Resample the probes")
    title(208, 6, "(b)  Omit one test question")
    dot(4, 21, 2.35, PAPER, INK, 0.95)
    text(10, 21, "Set A", 9)
    dot(45, 21, 2.45, INK, INK, 0.35)
    text(51, 21, "Set B", 9)
    cap(89, 21, 105, INK, 0.94)
    diamond(97, 21, 2.83)
    text(111, 21, "Mean and 95% CI", 9.0)
    data = []
    full = []
    for j, t in enumerate([24, 48]):
        titleh = "8 steps" if j == 0 else "32 steps"
        y = 60 + 62 * j
        factor = 10**j
        X = lambda v: 118 + 73 * v / factor
        line(X(0), y - 24, X(0), y + 23, INK, 0.62, (0, (2.4, 2.25)))
        line(X(-factor), y + 23, X(factor), y + 23, INK, 0.55)
        text(0, y - 26, titleh, 9.7, True)
        for n in [-1, 0, 1]:
            v = n * factor
            text(X(v), y + 30, f"{v:g}".replace("-", "−"), 8.5, a="center")
            line(X(v), y + 23, X(v), y + 25, INK, 0.55)
        comp = []
        for k, off in enumerate([-14, -4, 6]):
            yy = y + off
            text(33, yy, "Run " + str(k + 1), 8.72, False, INK, "right")
            a, b = [
                next(
                    float(r["delta_old16_new16_pp2"])
                    for r in byset
                    if int(r["end"]) == t
                    and int(r["seed"]) == 2026121201 + k
                    and r["probe_set"] == s
                )
                for s in ("first", "repeat")
            ]
            assert (a * b < 0) == (k == 0)
            comp.extend([a, b])
            dy = 2.15 if abs(X(a) - X(b)) < 5.5 else 0
            c = ACC if a * b < 0 else INK
            line(X(a), yy - dy, X(b), yy + dy, c, 1.12)
            dot(X(a), yy - dy, 2.36, PAPER, c, 1.0)
            dot(X(b), yy + dy, 2.36, c, c, 0.32)
            if k == 2 and j == 1:
                # The filled point nearly coincides with the zero line at print size.
                text(X(b) - 9.3, yy + dy, "B = " + fmt(b, 3), 8.4, False, INK, "right")
                line(X(b) - 7.55, yy + dy, X(b) - 2.48, yy + dy, INK, 0.48)
            if k == 0:
                for n in a, b:
                    text(min(184, max(51, X(n))), yy - 7.45, fmt(n, 2), 8.6, True, c, "center")
        r = next(
            r
            for r in pairs
            if r["scope"] == "three" and r["pair"] == "old16_minus_new16" and int(r["end"]) == t
        )
        avg, lo, hi = [float(r[k]) for k in ("delta_pp2", "q025", "q975")]
        assert abs(avg - np.mean(comp)) < 1e-11 and lo < 0 < hi
        text(33, y + 16, "Mean", 8.8, True, INK, "right")
        cap(X(lo), y + 16, X(hi), INK, 1.0)
        diamond(X(avg), y + 16, 2.65, INK)
        text(X(hi) + 4, y + 16, fmt(avg, 3), 8.55, True)
        omit = {
            int(s["omitted"].split("_")[-1]): float(s["without_pp2"])
            for s in loo
            if s["scope"] == "three" and s["pair"] == "old16_minus_new16" and int(s["end"]) == t
        }
        assert len(omit) == 24
        data.append(omit)
        full.append(avg)
    assert set(data[0]) == set(data[1])
    assert [{i for i, v in u.items() if v < 0} for u in data] == [{1021, 78, 1158}, {1158}]
    # Label every item that changes the ranking at either horizon.
    # Plot all 24 drop-one comparisons in each column, retaining exact x coordinates.
    ids = sorted({i for col in data for i, v in col.items() if v < 0})
    text(222, 21, "Omitted", 9.0, True, a="center")
    line(207, 27, 395, 27, INK, 0.55)
    line(207, 40, 395, 40, INK, 0.38)
    line(207, 78.2, 395, 78.2, INK, 0.55)
    for j, (xmin, xmax, ticks, lab, shift) in enumerate(
        [
            (-0.1, 0.16, [-0.1, 0, 0.15], "8 steps", 245),
            (-0.5, 1.12, [-0.5, 0, 1], "32 steps", 329),
        ]
    ):
        X = lambda v: shift + (v - xmin) / (xmax - xmin) * 64
        text(shift + 32, 21, lab, 9.5, True, a="center")
        for k, num in enumerate([None] + ids):
            v = full[j] if num is None else data[j][num]
            y = 33.5 + 12.65 * k
            if j == 0:
                text(222, y, "None" if num is None else str(num), 9.15, not num, a="center")
            text(
                shift + 45.1,
                y,
                fmt(v, 3),
                9.2,
                v < 0 or num is None,
                ACC if v < 0 else INK,
                "right",
            )
        b = 144.5
        line(X(0), 84, X(0), b, INK, 0.62, (0, (2.3, 1.85)))
        values = list(data[j].values())
        xx = np.array([X(v) for v in values])
        yy = spread(xx, 3.03)
        yy += 113.4 - (np.max(yy) + np.min(yy)) / 2
        assert min(yy) > 81 and max(yy) < 142
        for x, y, v in zip(xx, yy, values):
            if v < 0:
                square(x, y, 3.3)
            else:
                dot(x, y, 1.12, PAPER, INK, 0.54)
        line(shift, b, shift + 64, b, INK, 0.6)
        for value in ticks:
            line(X(value), b, X(value), b + 2.3, INK, 0.6)
            text(X(value), b + 8, format(value, "g").replace("-", "−"), 8.6, a="center")
    text(222, 103, "Centered", 8.9, a="center")
    text(222, 114, "MSE gap", 8.9, a="center")
    text(222, 125, "(pp²)", 8.9, a="center")
    text(0, 164, "Early 16 − Current 16, centered MSE (pp²)", 9.22)
    square(211, 164, 4.1)
    text(217, 164, "Early has lower loss", 8.95)
    dot(307, 164, 2.05, PAPER, INK, 0.8)
    text(313, 164, "Current has lower loss", 8.95)
    save("fig3_pairs")


if __name__ == "__main__":
    mechanism()
    budget()
    stability()
