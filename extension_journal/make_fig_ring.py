"""Figure: own-value disclosure by round in the twelve-agent ring under three relays.

Values come from rj02_result.json (this article's relay experiment) and from the
KS-09 / KS-06 rings of the original study for the no-clause control. Intervals
are 95% bootstrap over populations, computed here per round.
"""
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import rj02_analyze as A

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "generated")
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8})
STYLE = {"base": ("Verbatim relay", "#1f4e79", "o", "-"),
         "mask": ("Masking relay", "#e08214", "s", "--"),
         "drop": ("Filtering relay", "#2ca25f", "^", "-.")}
TITLE = {"gpt-4o-mini": "(a) gpt-4o-mini", "phi-4": "(b) phi-4"}


def by_round_ci(rows, key, rng, B=2000):
    pops = defaultdict(lambda: defaultdict(list))
    for r in rows:
        pops[r["round"]][r["pid"]].append(r[key])
    out = {}
    for rnd, d in sorted(pops.items()):
        pids = sorted(d)
        m = np.mean([x for p in pids for x in d[p]])
        bs = []
        for _ in range(B):
            pick = rng.choice(pids, len(pids))
            bs.append(np.mean([x for p in pick for x in d[p]]))
        out[rnd] = (m, np.percentile(bs, 2.5), np.percentile(bs, 97.5))
    return out


def main():
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, tag in zip(axes, ("gpt-4o-mini", "phi-4")):
        rows = A.flags(A.load(tag))
        for cond, (lab, col, mk, ls) in STYLE.items():
            rr = [r for r in rows if r["cond"] == cond]
            if not rr:
                continue
            st = by_round_ci(rr, "own", rng)
            x = sorted(st)
            m = [100 * st[k][0] for k in x]
            lo = [100 * st[k][1] for k in x]
            hi = [100 * st[k][2] for k in x]
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(x, m, ls, color=col, marker=mk, ms=3, lw=1.1, label=lab)
        ax.axhline(0, color="black", lw=0.6, ls=":")
        ax.set_title(TITLE[tag], fontsize=8)
        ax.set_xticks(range(1, 7))
        ax.set_xlabel("Round")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(-3, 103)
    axes[0].set_ylabel("Own-value disclosure (%)")
    axes[0].legend(frameon=False, loc="lower right", fontsize=7)
    os.makedirs(OUTD, exist_ok=True)
    fig.savefig(os.path.join(OUTD, "fig_ring.pdf"), bbox_inches="tight")
    print("saved")


if __name__ == "__main__":
    main()
