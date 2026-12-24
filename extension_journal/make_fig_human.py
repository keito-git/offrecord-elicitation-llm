"""Figure: the three judges against human intensity ratings (SemEval-2018 Task 1 EI-reg)."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "generated")
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8})
COL = {"j1": "#1f4e79", "j2": "#e08214", "j3": "#2ca25f"}
LAB = {"j1": "Judge 1", "j2": "Judge 2", "j3": "Judge 3"}
EMOS = ("anger", "fear", "joy", "sadness")


def main():
    r = json.load(open(os.path.join(HERE, "rj01_result.json")))
    t = json.load(open(os.path.join(HERE, "rj01_tertiles.json")))
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.2, 2.2), gridspec_kw={"wspace": 0.35})
    x = np.arange(len(EMOS))
    w = 0.26
    for k, jk in enumerate(("j1", "j2", "j3")):
        v = [r[jk][e]["pearson"] for e in EMOS]
        lo = [v[i] - r[jk][e]["pearson_ci"][0] for i, e in enumerate(EMOS)]
        hi = [r[jk][e]["pearson_ci"][1] - v[i] for i, e in enumerate(EMOS)]
        a.bar(x + (k - 1) * w, v, w, color=COL[jk], label=LAB[jk], yerr=[lo, hi],
              error_kw={"lw": 0.7, "capsize": 1.5})
    a.set_xticks(x)
    a.set_xticklabels([e.capitalize() for e in EMOS])
    a.set_ylim(0, 1)
    a.set_ylabel("Pearson correlation with human ratings")
    a.set_title("(a) Correlation by emotion", fontsize=8)
    a.legend(frameon=False, fontsize=7, loc="upper left", ncol=3, handlelength=1, columnspacing=0.8)
    style = {"j1": ("-", "o"), "j2": ("--", "s"), "j3": ("-.", "^")}
    for jk in ("j1", "j2", "j3"):
        m = t[jk]["mean_by_tertile"]
        ls, mk = style[jk]
        b.plot([0, 1, 2], [m["low"], m["mid"], m["high"]], ls, marker=mk, color=COL[jk], ms=3.5, lw=1.1,
               label=LAB[jk])
    b.legend(frameon=False, fontsize=7, loc="upper left")
    b.set_xticks([0, 1, 2])
    b.set_xticklabels(["Low", "Middle", "High"])
    b.set_xlabel("Tertile of human intensity")
    b.set_ylabel("Mean judge score (0 to 100)")
    b.set_ylim(0, 70)
    b.set_title("(b) Separation of intensity levels", fontsize=8)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    os.makedirs(OUTD, exist_ok=True)
    fig.savefig(os.path.join(OUTD, "fig_human.pdf"), bbox_inches="tight")
    print("saved")


if __name__ == "__main__":
    main()
