"""Figure: removing the audience under the spoken register, across all conditions.

Panel (a) is the change in context sensitivity (eta^2_c, audience absent minus
present). Panel (b) is the signed level test in public settings (mean intensity
with the audience absent minus present); withholding predicts a positive value.
All values are read from result JSON files; nothing is typed by hand.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
EXP = os.path.join(ROOT, "analysis")
RB = os.path.join(ROOT, "extension_review")
OUTD = os.path.join(HERE, "generated")
GENS = ("gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b")
LABEL = {"gpt-4o-mini": "gpt-4o-mini", "qwen3-8b": "Qwen3-8B", "phi-4": "phi-4",
         "olmo2-7b": "OLMo-2-7B", "gpt-4o": "gpt-4o", "gpt-4.1": "gpt-4.1",
         "deepseek-v3.2": "DeepSeek-V3.2", "qwen3-235b": "Qwen3-235B",
         "mistral-large": "Mistral-Large"}

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 8})


def j(*p):
    return json.load(open(os.path.join(*p)))


def rows():
    """(group, label, d_ctx, ci, signed, signed_ci); signed may be None."""
    out = []
    ks07, ks10 = j(EXP, "ks07_result.json"), j(EXP, "ks10_result.json")
    rb02, rb05 = j(RB, "rb02_audience_publicity.json"), j(RB, "rb05_result.json")
    rb08, rb09 = j(RB, "rb08_result.json"), j(RB, "rb09_result.json")
    for g in GENS:
        a = ks07[g]["audience_on_ctx_spoken"]
        s = rb02[g]["signed"]["spoken|public"]
        out.append(("Anger, gratitude", LABEL[g], a["change"], a["ci95"], s["diff"], s["ci95"]))
    for g in GENS:
        a = ks10[g]["audience_on_ctx_spoken"]
        out.append(("Sadness", LABEL[g], a["change"], a["ci95"], None, None))
    for g in GENS:
        v = rb09[f"{g}|spoken"]
        out.append(("Fear", LABEL[g], v["audience_on_ctx"]["change"], v["audience_on_ctx"]["ci95"],
                    v["signed_public"]["diff"], v["signed_public"]["ci95"]))
    for cond, grp in (("para1", "Wording 2"), ("para2", "Wording 3"), ("temp07", "Temperature 0.7")):
        for g in GENS:
            if g == "gpt-4o-mini":
                v = rb05[cond]
                sp = v["signed"]["public"]
            else:
                v = rb08[f"{g}|{cond}"]
                sp = v["signed_public"]
            out.append((grp, LABEL[g], v["audience_on_ctx"]["change"], v["audience_on_ctx"]["ci95"],
                        sp["diff"], sp["ci95"]))
    for m in ("gpt-4o", "gpt-4.1", "deepseek-v3.2", "qwen3-235b", "mistral-large"):
        v = rb05[m]
        sp = v["signed"]["public"]
        out.append(("Larger models", LABEL[m], v["audience_on_ctx"]["change"],
                    v["audience_on_ctx"]["ci95"], sp["diff"], sp["ci95"]))
    return out


def main():
    rs = rows()
    n = len(rs)
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 6.4), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    ys = list(range(n))[::-1]
    groups = []
    for (grp, lab, d, ci, s, sci), y in zip(rs, ys):
        for ax, val, c in ((axes[0], d, ci), (axes[1], s, sci)):
            if val is None:
                continue
            below = c[1] < 0
            above = c[0] > 0
            col = "#c0392b" if below else ("#2c7fb8" if above else "#4d4d4d")
            ax.plot(c, [y, y], color=col, lw=1.0)
            ax.plot(val, y, "o", ms=3.2, color=col)
        if not groups or groups[-1][0] != grp:
            groups.append([grp, y, y])
        else:
            groups[-1][2] = y
    for ax in axes:
        ax.axvline(0, color="black", lw=0.6, ls=":")
        for k, (_, top, bot) in enumerate(groups):
            if k % 2 == 0:
                ax.axhspan(bot - 0.5, top + 0.5, color="#f2f2f2", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[1] for r in rs])
    for grp, top, bot in groups:
        axes[0].text(-0.62, (top + bot) / 2, grp, transform=axes[0].get_yaxis_transform(),
                     ha="right", va="center", fontsize=8, style="italic")
    axes[0].set_xlabel(r"Change in $\eta^2_c$ when the audience is removed")
    axes[1].set_xlabel("Change in mean intensity, public settings")
    axes[0].set_title("(a) Context sensitivity", fontsize=8)
    axes[1].set_title("(b) Signed level test", fontsize=8)
    axes[0].set_ylim(-0.7, n - 0.3)
    os.makedirs(OUTD, exist_ok=True)
    fig.savefig(os.path.join(OUTD, "fig_scope.pdf"), bbox_inches="tight")
    print(n, "rows")
    for r in rs:
        print(r[0], r[1], round(r[2], 4), [round(x, 4) for x in r[3]],
              None if r[4] is None else round(r[4], 2))


if __name__ == "__main__":
    main()
