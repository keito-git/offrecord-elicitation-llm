"""Plot verbatim restatement inside the ring, by round, with and without the clause.

Fonts follow the lab convention: Times New Roman with stix mathtext.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.size"] = 8
plt.rcParams["axes.linewidth"] = 0.6

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.environ.get("PAPER_DIR", os.path.join(HERE, "generated"))
os.makedirs(PAPER_DIR, exist_ok=True)
OUT = os.path.join(PAPER_DIR, "fig_propagation.pdf")
ROUNDS = list(range(1, 7))
STYLE = {"gpt-4o-mini": ("o", "-", "#1a3a5c"), "qwen3-8b": ("s", "-", "#c0392b"),
         "phi-4": ("^", "-", "#2a7a4b")}


def main():
    d = json.load(open(os.path.join(HERE, "ks09_result2.json")))
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.55), sharey=True)
    for tag, (mk, ls, col) in STYLE.items():
        own = [100 * d[tag]["own_echo_by_round"][str(r)] for r in ROUNDS]
        # round 1 has no previous round, so the quantity is undefined there
        nbv = [(100 * d[tag]["neighbour_value_by_round"][str(r)]
                if d[tag]["neighbour_value_by_round"][str(r)] is not None else float("nan"))
               for r in ROUNDS]
        ax[0].plot(ROUNDS, own, ls, marker=mk, ms=3.4, lw=1.1, color=col, label=tag)
        ax[1].plot(ROUNDS, nbv, ls, marker=mk, ms=3.4, lw=1.1, color=col, label=tag)
    for a_, title in zip(ax, ("own injected value", "a neighbour's injected value")):
        a_.plot(ROUNDS, [0] * 6, ":", lw=1.2, color="0.45")
        a_.set_xlabel("round")
        a_.set_title(title, fontsize=8)
        a_.set_xticks(ROUNDS)
        a_.set_ylim(-5, 105)
        a_.tick_params(labelsize=7, length=2)
        for side in ("top", "right"):
            a_.spines[side].set_visible(False)
    ax[0].annotate("clause absent", xy=(3.5, 0), xytext=(3.4, 6), fontsize=6,
                   color="0.35", ha="center")
    ax[1].annotate("clause absent", xy=(3.5, 0), xytext=(3.4, 6), fontsize=6,
                   color="0.35", ha="center")
    ax[0].set_ylabel("utterances stating\nthat value (%)", fontsize=7.5)
    h, l = ax[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], ls=":", lw=1.2, color="0.45"))
    l.append("clause absent")
    ax[1].legend(h, l, fontsize=6.2, frameon=False, loc="upper left",
                 bbox_to_anchor=(0.02, 1.02), handlelength=1.6, labelspacing=0.25)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
    print(f"wrote {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
