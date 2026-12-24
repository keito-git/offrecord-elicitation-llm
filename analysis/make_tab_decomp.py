"""Emit the asymmetric-contrast table.

The conventional contrast is summarised per generator rather than per channel:
how far context sensitivity falls between the public utterance and the bare
private note, tested on the ratio itself, and how state verbalisation moves
across the three channels. Per-channel intervals are released with the data.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.environ.get("PAPER_DIR", os.path.join(HERE, "generated"))
os.makedirs(PAPER_DIR, exist_ok=True)
DEC = os.path.join(HERE, "ks02c_decomposition.json")
COL = os.path.join(HERE, "ks02e_collapse.json")
OUT = os.path.join(PAPER_DIR, "tab_decomp.tex")
ORDER = ["gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b"]


def main():
    d = json.load(open(DEC))
    c = json.load(open(COL))
    st = c["_stratified"]
    lines = [
        r"\begin{table}[t]",
        r"\caption{The conventional asymmetric contrast. The ratio is $\eta^2_c$ in the "
        r"public utterance over that in the bare private note; $^\ast$ marks an interval "
        r"excluding one. Pooled across generators the reduction reaches $z = "
        + f"{st['z']:.2f}$.}}",
r"\label{tab:decomp}",
        r"\scriptsize",
        r"\centering",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{$\eta^2_c$ ratio} & \multicolumn{3}{c}{$\eta^2_f$} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
        r"Generator & ratio & 95\% CI & public & bare priv.\ & priv.+rep.\ \\",
        r"\midrule",
    ]
    for tag in ORDER:
        r = c[tag]["ratio"]
        lo, hi = c[tag]["ratio_ci95"]
        sig = lo > 1
        rs = "%.2f" % r
        cs = ("$[%.2f, %.2f]$" % (lo, hi)) + (r"$^\ast$" if sig else "")
        v = d[tag]
        lines.append(
            f"{tag} & {rs} & {cs} & {v['public']['felt_eta2']:.4f} "
            f"& {v['bare_private']['felt_eta2']:.4f} "
            f"& {v['private']['felt_eta2']:.4f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(OUT, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {os.path.abspath(OUT)}")
    print("\n".join(lines[10:-4]))


if __name__ == "__main__":
    main()
