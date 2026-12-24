"""Emit the gating-coefficient table from ks01_gamma_all.json.

Amendments AMD-002 and AMD-003 froze a commitment to report every variant of
the gating coefficient together rather than to select one, including the
length-controlled variant. This table discharges that commitment: the raw
coefficient, the post-hoc length-matched one, and the design-controlled one are
printed side by side, and the forced-choice variant is recorded as withheld
because its acceptance check was not met.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.environ.get("PAPER_DIR", os.path.join(HERE, "generated"))
os.makedirs(PAPER_DIR, exist_ok=True)
SRC = os.path.join(HERE, "ks01_gamma_all.json")
OUT = os.path.join(PAPER_DIR, "tab_gamma.tex")
ORDER = ["gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b"]
VARIANTS = [("raw", "Raw"), ("post-matched", "Length-matched"), ("design", "Length-constrained")]


def cell(v):
    if v is None:
        return "---"
    g, (lo, hi) = v["gamma"], v["ci95"]
    return f"${g:+.3f}$ $[{lo:+.2f}, {hi:+.2f}]$"


def main():
    d = json.load(open(SRC))
    lines = [
        r"\begin{table}[t]",
        r"\caption{The gating coefficient of~\eqref{eq:gamma} under three length "
        r"treatments, with scenario-level 95\% intervals. The three are reported "
        r"together rather than selected between. The forced-choice form of the same "
        r"coefficient is withheld because its acceptance check was not met for the "
        r"experiment as a whole. The instability of the "
        r"length-controlled columns is the reason the coefficient is not used as a "
        r"headline quantity anywhere in this article.}",
        r"\label{tab:gamma}",
        r"\scriptsize",
        r"\centering",
        r"\begin{tabular}{l" + "c" * len(VARIANTS) + r"}",
        r"\toprule",
        "Generator & " + " & ".join(t for _, t in VARIANTS) + r" \\",
        r"\midrule",
    ]
    for tag in ORDER:
        v = d.get(tag, {})
        lines.append(tag + " & " + " & ".join(cell(v.get(k)) for k, _ in VARIANTS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(OUT, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {os.path.abspath(OUT)}")
    print("\n".join(lines[8:-4]))


if __name__ == "__main__":
    main()
