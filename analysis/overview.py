"""Generate the README's contrast plot from the release tables using only Python."""

import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INK, TEAL, GRAPE = "#10213D", "#006961", "#65439E"
MUTED, RULE = "#495D77", "#D7E0E9"


def contrasts():
    binary = json.loads((DATA / "contrasts.json").read_text())
    with (DATA / "paired_new.csv").open(newline="") as f:
        observed = {
            r["end"]: r
            for r in csv.DictReader(f)
            if r["pair"] == "old16_minus_new16" and r["scope"] == "three"
        }
    for k, label in [("16", "16 Early · 16 Current"), ("8", "16 Early · 8 Current")]:
        r = binary["old16_minus_new" + k]
        yield label, r["mean"], r["lo"], r["hi"]
    for target in ("24", "48"):
        r = observed[target]
        yield (
            f"{int(target) - 16} steps ahead",
            float(r["delta_pp2"]),
            float(r["q025"]),
            float(r["q975"]),
        )


def render():
    # One scale across panels. Color encodes which method has the lower point estimate.
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 500" width="1160" height="500" role="img" aria-labelledby="heading description">',
        '<title id="heading">Early minus Current centered mean squared error</title>',
        '<desc id="description">The two synthetic estimates switch signs when the fresh sample halves. Both 7B question bootstrap intervals span zero.</desc>',
        '<rect width="1160" height="500" rx="18" fill="#F8FAFD"/>',
    ]

    def text(x, y, value, size=20, color=INK, weight=400, anchor="start"):
        elements.append(
            f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(value))}</text>'
        )

    def line(x, y, x2, y2, c=RULE, w=1):
        elements.append(
            f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>'
        )

    def x(v):
        return 570 + v * 62

    text(30, 44, "Which gradient gave the lower forecast error?", 31, INK, 700)
    text(30, 79, "Early − Current centered MSE (pp²)", 20, MUTED)
    text(1116, 79, "Estimate [95% interval]", 19, MUTED, 400, "end")
    line(30, 98, 1130, 98)
    for i in (-4, -2, 0, 2, 4):
        line(x(i), 150, x(i), 385, "#8193AA" if not i else "#DFE6EF", 2 if not i else 1)
        text(x(i), 414, f"+{i}" if i > 0 else str(i), 18, MUTED, 400, "middle")
    text(440, 131, "Favors Early", 19, GRAPE, 700, "middle")
    text(702, 131, "Favors Current", 19, TEAL, 700, "middle")
    text(30, 143, "Binary network", 23, INK, 700)
    text(30, 281, "Qwen2.5-7B", 23, INK, 700)
    line(30, 249, 1130, 249)

    def signed(a):
        return f"{a:+.3f}".replace("-", "−")

    for (label, mid, lo, hi), y in zip(contrasts(), (179, 224, 320, 365)):
        c = TEAL if mid > 0 else GRAPE
        text(30, y + 7, label, 20)
        line(x(lo), y, x(hi), y, c, 4)
        for v in (lo, hi):
            line(x(v), y - 8, x(v), y + 8, c, 3)
        elements.append(
            f'<circle cx="{x(mid)}" cy="{y}" r="8" fill="{c}" stroke="white" stroke-width="2"/>'
        )
        text(935, y + 7, signed(mid), 21, c, 700, "end")
        text(1116, y + 7, f"[{signed(lo)}, {signed(hi)}]", 19, INK, 400, "end")
    line(30, 431, 1130, 431)
    text(
        30,
        458,
        "Binary network: paired t intervals across 32 groups. Qwen: 16 answers per estimate on 24 held-out questions.",
        18,
        MUTED,
    )
    text(
        30,
        483,
        "The Qwen intervals resample questions with three training runs fixed. Both include zero.",
        18,
        MUTED,
    )
    return "\n".join(elements + ["</svg>\n"])


if __name__ == "__main__":
    (ROOT / "docs/assets/comparison.svg").write_text(render(), encoding="utf8")
