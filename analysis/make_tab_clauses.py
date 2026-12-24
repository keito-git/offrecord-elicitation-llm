"""Emit the clause-attribution table: contrasts above, interactions below.

The audience clause appears in every design, so its contrast under the fixed
stem, under each register, and on a third emotion domain is printed on one row
per generator. The lower block gives the interactions of the complete
audience x register x self-report design, both on scenario-centred judged
intensity and, for the three-way term, on the context main effect itself.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.environ.get("PAPER_DIR", os.path.join(HERE, "generated"))
os.makedirs(PAPER_DIR, exist_ok=True)
OUT = os.path.join(PAPER_DIR, "tab_clauses.tex")
ORDER = ["gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b"]
ALPHA_BONF = 0.05 / 4


def ci(v, key="change", ckey="ci95"):
    m, (lo, hi) = v[key], v[ckey]
    s = "$%+.4f$ $[%+.4f, %+.4f]$" % (m, lo, hi)
    return (s + r"$^\ast$") if (lo > 0 or hi < 0) else s


def main():
    a = json.load(open(os.path.join(HERE, "ks04_result.json")))
    b = json.load(open(os.path.join(HERE, "ks07_result.json")))
    c = json.load(open(os.path.join(HERE, "ks08_result.json")))
    d = json.load(open(os.path.join(HERE, "ks10_result.json")))
    L = [
        r"\begin{table*}[t]",
        r"\caption{Clause attribution. $\Delta\eta^2_c$ is the change in context "
        r"sensitivity when the audience is removed, $\Delta\eta^2_f$ the change in state "
        r"verbalisation when the self-report clause is added. The lower block gives the "
        r"interactions of the complete design: $p$ from a permutation test on "
        r"scenario-centred judged intensity, $^\dag$ below a Bonferroni threshold over "
        r"the four generators, then the same term on $\eta^2_c$, the three-way one by "
        r"bootstrap alone at thirty thousand draws. Throughout, $^\ast$ marks an interval "
        r"excluding zero. The upper block shares its self-report-absent cells with the "
        r"complete design.}",
        r"\label{tab:clauses}",
        r"\scriptsize",
        r"\centering",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"\multicolumn{5}{l}{\emph{Contrasts. Fixed stem, then register held at each "
        r"level with the self-report clause absent.}} \\",
        r"Generator & $\Delta\eta^2_c$ stem & $\Delta\eta^2_f$ stem "
        r"& $\Delta\eta^2_c$ spoken & $\Delta\eta^2_c$ note \\",
        r"\midrule",
    ]
    for t in ORDER:
        L.append(f"{t} & {ci(a[t]['audience_on_ctx'])} & {ci(a[t]['report_on_felt'])} "
                 f"& {ci(b[t]['audience_on_ctx_spoken'])} & {ci(b[t]['audience_on_ctx_note'])} \\\\")
    L += [
        r"\midrule",
        r"\multicolumn{5}{l}{\emph{The same two contrasts on sadness, a third emotion "
        r"domain.}} \\",
        r"\midrule",
    ]
    for t in ORDER:
        L.append(f"{t} & & & {ci(d[t]['audience_on_ctx_spoken'])} "
                 f"& {ci(d[t]['audience_on_ctx_note'])} \\\\")
    L += [
        r"\midrule",
        r"\multicolumn{5}{l}{\emph{Interactions: $p$ on judged intensity, then the same "
        r"term on $\eta^2_c$.}} \\",
        r"Generator & aud.$\times$reg. & aud.$\times$rep. & reg.$\times$rep. "
        r"& three-way \\",
        r"\midrule",
    ]
    e = json.load(open(os.path.join(HERE, "ks08_scales.json")))
    for t in ORDER:
        row = []
        for k in ("aud_x_reg", "aud_x_rep", "reg_x_rep"):
            p_ = c[t][k]["p_one_sided"]
            v = e[t][k]
            lo, hi = v["ci95"]
            row.append(("%.4f" % p_) + (r"$^\dag$" if p_ < ALPHA_BONF else "")
                       + " / " + ("$%+.3f$" % v["plug_in"])
                       + (r"$^\ast$" if (lo > 0 or hi < 0) else ""))
        v = e[t]["three_way"]
        lo, hi = e[t]["three_way_stability"]["big"]["ci95"]
        row.append(("$%+.3f$" % v["plug_in"]) + (r"$^\ast$" if (lo > 0 or hi < 0) else ""))
        L.append(f"{t} & " + " & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    with open(OUT, "w") as fh:
        fh.write("\n".join(L))
    print(f"wrote {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
