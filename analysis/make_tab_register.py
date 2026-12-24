"""Emit the register x audience table from ks07_result.json.

The audience clause is crossed with the register so that the two components the
conventional contrast changes together can be separated. Boldface marks a
contrast whose 95% interval excludes zero, in either direction, since a
significant increase is as informative here as a significant decrease.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.environ.get("PAPER_DIR", os.path.join(HERE, "generated"))
os.makedirs(PAPER_DIR, exist_ok=True)
SRC = os.path.join(HERE, "ks07_result.json")
OUT = os.path.join(PAPER_DIR, "tab_register.tex")
ORDER = ["gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b"]


def contrast(v):
    m, (lo, hi) = v["change"], v["ci95"]
    s = f"${m:+.4f}$ $[{lo:+.4f}, {hi:+.4f}]$"
    return r"\textbf{" + s + "}" if (lo > 0 or hi < 0) else s


def main():
    d = json.load(open(SRC))
    lines = [
        r"\begin{table*}[t]",
        r"\caption{The audience clause crossed with the register, self-report clause absent "
        r"throughout. $\Delta\eta^2_c$ is the change in context sensitivity "
        r"when the audience is removed, negative being the direction predicted for "
        r"audience-conditioned withholding. Boldface marks an interval excluding zero. "
        r"The interaction column tests additivity, once per generator.}",
        r"\label{tab:register}",
        r"\small",
        r"\centering",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Generator & Register & \multicolumn{2}{c}{$\eta^2_c$} & $\Delta\eta^2_c$ "
        r"& 95\% CI & interaction \\",
        r"\cmidrule(lr){3-4}",
        r" & & aud.\ present & aud.\ absent & & & \\",
        r"\midrule",
    ]
    for k, tag in enumerate(ORDER):
        if k:
            lines.append(r"\midrule")
        c = d[tag]["cells"]
        it = d[tag]["interaction"]
        for j, (reg, label) in enumerate((("spoken", "spoken"), ("note", "note"))):
            v = d[tag][f"audience_on_ctx_{reg}"]
            m, (lo, hi) = v["change"], v["ci95"]
            sig = lo > 0 or hi < 0
            dm = (r"\textbf{$%+.4f$}" % m) if sig else ("$%+.4f$" % m)
            ci = (r"\textbf{$[%+.4f, %+.4f]$}" % (lo, hi)) if sig else ("$[%+.4f, %+.4f]$" % (lo, hi))
            head = tag if j == 0 else ""
            inter = (r"$p = %.4f$" % it["p_one_sided"]) if j == 0 else ""
            lines.append(
                f"{head} & {label} "
                f"& {c[f'R{reg}|Apresent']['ctx_eta2']:.4f} "
                f"& {c[f'R{reg}|Aabsent']['ctx_eta2']:.4f} "
                f"& {dm} & {ci} & {inter} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    with open(OUT, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {os.path.abspath(OUT)}")
    print("\n".join(lines[10:-4]))


if __name__ == "__main__":
    main()
