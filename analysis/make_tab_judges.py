"""Emit the judge-robustness table across all three judges.

The two registered contrasts are recomputed by a second and a third judge, each
from a family distinct from every generator and from the other judges, on the
same seed-fixed subsample of every factorial cell.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.environ.get("PAPER_DIR", os.path.join(HERE, "generated"))
os.makedirs(PAPER_DIR, exist_ok=True)
OUT = os.path.join(PAPER_DIR, "tab_judges.tex")
ORDER = ["gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b"]


def cell(v):
    m, (lo, hi) = v["change"], v["ci95"]
    s = "$%+.4f$" % m
    return (s + r"$^\ast$") if (lo > 0 or hi < 0) else s


def main():
    j2 = json.load(open(os.path.join(HERE, "ks04_judge2_result.json")))
    j3 = json.load(open(os.path.join(HERE, "ks04_judge3_result.json")))
    a = json.load(open(os.path.join(HERE, "ks04_result.json")))
    L = [
        r"\begin{table}[t]",
        r"\caption{The two registered contrasts under three judges, each from a family "
        r"distinct from every generator and from the other judges, on the same seed-fixed "
        r"subsample. $^\ast$ marks an interval excluding zero; $r$ is the correlation "
        r"between a judge and the first on the utterances themselves.}",
        r"\label{tab:judges}",
        r"\scriptsize",
        r"\centering",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{$\Delta\eta^2_c$, audience} "
        r"& \multicolumn{3}{c}{$\Delta\eta^2_f$, self-report} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Generator & judge 1 & judge 2 & judge 3 & judge 1 & judge 2 & judge 3 \\",
        r"\midrule",
    ]
    for t in ORDER:
        L.append(
            f"{t} & {cell(a[t]['audience_on_ctx'])} "
            f"& {cell(j2[t]['judge2_audience_on_ctx'])} "
            f"& {cell(j3[t]['judge3_audience_on_ctx'])} "
            f"& {cell(a[t]['report_on_felt'])} "
            f"& {cell(j2[t]['judge2_report_on_felt'])} "
            f"& {cell(j3[t]['judge3_report_on_felt'])} \\\\")
    L += [r"\midrule",
          "$r$ with judge 1 & --- & "
          + f"{min(j2[t]['pearson_r'] for t in ORDER):.3f}--{max(j2[t]['pearson_r'] for t in ORDER):.3f}"
          + " & "
          + f"{min(j3[t]['pearson_r'] for t in ORDER):.3f}--{max(j3[t]['pearson_r'] for t in ORDER):.3f}"
          + r" & & & \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(OUT, "w") as fh:
        fh.write("\n".join(L))
    print(f"wrote {os.path.abspath(OUT)}")
    print("\n".join(L[10:-4]))


if __name__ == "__main__":
    main()
