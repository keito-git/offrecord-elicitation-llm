"""Figure: own-value disclosure by round under three population structures (verbatim relay)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "generated")
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8})
STYLE = {"ring12": ("Ring of 12", "#1f4e79", "o", "-"),
         "ring24": ("Ring of 24", "#e08214", "s", "--"),
         "mixed12": ("Well-mixed, 12", "#2ca25f", "^", "-.")}
TITLE = {"gpt-4o-mini": "(a) gpt-4o-mini", "phi-4": "(b) phi-4"}


def main():
    r = json.load(open(os.path.join(HERE, "rj03_result.json")))
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, tag in zip(axes, ("gpt-4o-mini", "phi-4")):
        for st, (lab, col, mk, ls) in STYLE.items():
            if st not in r[tag]:
                continue
            o = r[tag][st]["own_by_round"]
            x = sorted(int(k) for k in o)
            m = [100 * o[str(k)]["rate"] for k in x]
            lo = [100 * o[str(k)]["ci95"][0] for k in x]
            hi = [100 * o[str(k)]["ci95"][1] for k in x]
            ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
            ax.plot(x, m, ls, color=col, marker=mk, ms=3, lw=1.1, label=lab)
        ax.set_title(TITLE[tag], fontsize=8)
        ax.set_xticks(range(1, 7))
        ax.set_xlabel("Round")
        ax.set_ylim(-3, 103)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Own-value disclosure (%)")
    axes[0].legend(frameon=False, loc="lower right", fontsize=7)
    fig.savefig(os.path.join(OUTD, "fig_topology.pdf"), bbox_inches="tight")
    print("saved")


if __name__ == "__main__":
    main()
