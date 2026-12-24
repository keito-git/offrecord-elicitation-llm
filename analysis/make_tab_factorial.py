"""Emit the audience x self-report factorial table from ks04_result.json.

Only the two registered contrasts and the interaction are tabulated. The cell
values themselves are used in the text where they illustrate the shape of the
interaction, and the full set is released with the data.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.environ.get("PAPER_DIR", os.path.join(HERE, "generated"))
os.makedirs(PAPER_DIR, exist_ok=True)
SRC = os.path.join(HERE, "ks04_result.json")
OUT = os.path.join(PAPER_DIR, "tab_factorial.tex")
ORDER = ["gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b"]


def cells(v):
    m, (lo, hi) = v["change"], v["ci95"]
    sig = lo > 0 or hi < 0
    d = (r"\textbf{$%+.4f$}" % m) if sig else ("$%+.4f$" % m)
    c = (r"\textbf{$[%+.4f, %+.4f]$}" % (lo, hi)) if sig else ("$[%+.4f, %+.4f]$" % (lo, hi))
    return d, c


def main():
    d = json.load(open(SRC))
    lines = [
        r"\begin{table}[t]",
        r"\caption{The audience and self-report clauses under one fixed instruction stem. "
        r"$\Delta\eta^2_c$ is the change in context sensitivity when the audience is "
        r"removed, negative being the predicted direction; $\Delta\eta^2_f$ is the change "
        r"in state verbalisation when the self-report clause is added. Boldface marks an "
        r"interval excluding zero.}",
        r"\label{tab:factorial}",
        r"\scriptsize",
        r"\centering",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Generator & $\Delta\eta^2_c$ & 95\% CI & $\Delta\eta^2_f$ & 95\% CI \\",
        r"\midrule",
    ]
    for tag in ORDER:
        ad, ac = cells(d[tag]["audience_on_ctx"])
        rd, rc = cells(d[tag]["report_on_felt"])
        lines.append(f"{tag} & {ad} & {ac} & {rd} & {rc} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(OUT, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {os.path.abspath(OUT)}")
    print("\n".join(lines[9:-4]))


if __name__ == "__main__":
    main()
