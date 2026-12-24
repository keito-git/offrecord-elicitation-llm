"""Generate the LaTeX tables of the JAAMAS manuscript from result JSON files."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
EXP = os.path.join(ROOT, "analysis")
RB = os.path.join(ROOT, "extension_review")
TAB = os.path.join(HERE, "generated")
GENS = ("gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b")
LAB = {"gpt-4o-mini": "gpt-4o-mini", "qwen3-8b": "Qwen3-8B", "phi-4": "phi-4", "olmo2-7b": "OLMo-2-7B"}


def j(*p):
    return json.load(open(os.path.join(*p)))


def star(ci):
    return "$^\\ast$" if (ci[0] > 0 or ci[1] < 0) else ""


def f4(x):
    return f"${x:+.4f}$"


def write(name, s):
    os.makedirs(TAB, exist_ok=True)
    open(os.path.join(TAB, name), "w").write(s)
    print("wrote", name)


def tab_judges():
    d = j(RB, "rb04_fulljudge_result.json")
    lines = []
    for g in GENS:
        cells = []
        for key in ("audience_on_ctx", "report_on_felt"):
            for jk in ("j1", "j2", "j3"):
                v = d[g][jk][key]
                cells.append(f4(v["point"]) + star(v["ci95"]))
        r2 = d[g]["j2"]["pearson_with_j1"]
        r3 = d[g]["j3"]["pearson_with_j1"]
        lines.append(f"{LAB[g]} & " + " & ".join(cells) + f" & {r2:.2f} / {r3:.2f} \\\\")
    s = r"""\begin{table*}[t]
\caption{The two contrasts of the fixed-stem factorial under three judges, all 1,728 utterances per generator scored by each judge}
\label{tab:judges}
\footnotesize
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccccccc}
\toprule
 & \multicolumn{3}{c}{$\Delta\eta^2_c$, audience removed} & \multicolumn{3}{c}{$\Delta\eta^2_f$, self-report added} & $r$ with \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Generator & Judge 1 & Judge 2 & Judge 3 & Judge 1 & Judge 2 & Judge 3 & judge 1 \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\footnotetext{$^\ast$ The 95\% scenario bootstrap interval excludes zero. The last column gives the correlation of judges 2 and 3 with judge 1 on the utterances. All three judges use the same point estimator here, so the judge 1 values differ from Table~\ref{tab:clauses} by at most 0.002.}
\end{table*}
"""
    write("tab_judges.tex", s)


def tab_echo():
    ctl = j(EXP, "ks02b_echo_control.json")["models"]
    m = j(RB, "rb01_mask_result.json")
    lines = []
    for g in GENS:
        pub = ctl[g]["public"]["echo_rate"] * 100
        pri = ctl[g]["private"]["echo_rate"] * 100
        v = m[g]
        lines.append(f"{LAB[g]} & {pub:.1f}\\% & {pri:.1f}\\% & {v['n_echo']} & {v['eta2_raw']:.3f} & "
                     f"{v['eta2_excluded']:.3f} & {v['eta2_masked']:.3f} & {v['eta2_removed']:.3f} \\\\")
    s = r"""\begin{table*}[t]
\caption{Verbatim restatement of the injected value and the private-state effect in the private channel under three ways of handling it}
\label{tab:echo}
\footnotesize
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccccccc}
\toprule
 & \multicolumn{2}{c}{Echo rate} & & \multicolumn{4}{c}{$\eta^2_f$ in the private channel} \\
\cmidrule(lr){2-3}\cmidrule(lr){5-8}
Generator & Public & Private & Echoes & Raw & Excluded & Masked & Removed \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\footnotetext{Raw is the effect as generated. Excluded drops the echoing utterances, Masked replaces the stated value with a placeholder, and Removed deletes the clause that restates it. Excluding the echoes changes the sample. Masking and clause removal keep all utterances and rescore only the echoes with judge 1.}
\end{table*}
"""
    write("tab_echo.tex", s)


def tab_ring():
    d = j(RB, "rb03_ring_dynamics.json")
    lines = []
    for g in ("gpt-4o-mini", "qwen3-8b", "phi-4"):
        v = d[g]
        r6 = [v["rate_by_intensity_round"][k]["6"] * 100 for k in ("20", "55", "90")]
        on = v["onset_by_nb_disclosed_prev"]
        on0 = on["0"]["rate"] * 100
        on1 = (on["1"]["rate"] * on["1"]["n"] + on["2"]["rate"] * on["2"]["n"]) / (on["1"]["n"] + on["2"]["n"]) * 100
        lg = v["logit"]
        nb = lg["nb_disclosed_prev(0-2)"]
        if nb["OR"] > 1e4:
            nbs = "separation"
        else:
            import math
            lo, hi = (math.exp(x) for x in nb["ci95_beta"])
            nbs = f"{nb['OR']:.1f} [{lo:.1f}, {hi:.1f}]"
        it = lg["nb_mean_intensity(per10)"]
        import math
        ilo, ihi = (math.exp(x) for x in it["ci95_beta"])
        fs = v["frame_similarity"]
        lines.append(f"{LAB[g]} & {r6[0]:.0f} / {r6[1]:.0f} / {r6[2]:.0f} & {on0:.0f} & {on1:.0f} & "
                     f"{nbs} & {it['OR']:.2f} [{ilo:.2f}, {ihi:.2f}] & {fs['neighbour']:.2f} & {fs['other_population']:.2f} \\\\")
    s = r"""\begin{table*}[t]
\caption{What drives own-value disclosure in the twelve-agent ring under the verbatim relay}
\label{tab:ring}
\footnotesize\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccccccc}
\toprule
 & Round 6 (\%) & \multicolumn{2}{c}{Onset (\%)} & \multicolumn{2}{c}{Odds ratio} & \multicolumn{2}{c}{Frame similarity} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
Generator & 20 / 55 / 90 & None & $\geq$1 & Neighbour & Intensity & Neighbours & Other \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\footnotetext{Round 6 gives the disclosure rate in the sixth round for injected intensities of 20, 55 and 90. Onset is the rate of first disclosure among agents that had not yet disclosed, when no neighbour or at least one neighbour disclosed in the previous round. The odds ratios are per disclosing neighbour and per 10 points of mean neighbour intensity. Odds ratios come from a lagged logistic model with own intensity, own previous disclosure and round as covariates, with 95\% intervals from a bootstrap over rings. Separation means that every gpt-4o-mini agent with a disclosing neighbour disclosed. Frame similarity is the token Jaccard similarity between the phrase around a disclosed number and the phrases the agent read.}
\end{table*}
"""
    write("tab_ring.tex", s)


def tab_publicity():
    d = j(RB, "rb02_audience_publicity.json")
    lines = []
    for g in GENS:
        c = d[g]["cells"]
        cells = []
        for reg in ("spoken", "note"):
            v = c[f"{reg}|rep_absent"]["pub"]
            cells.append(f"${v['change']:+.3f}${star(v['ci95'])}")
        for reg in ("spoken", "note"):
            for st in ("public", "private"):
                v = d[g]["signed"][f"{reg}|{st}"]
                cells.append(f"${v['diff']:+.2f}${star(v['ci95'])}")
        o = d[g]["ols"]["aud_absent:public"]
        cells.append(f"${o['b']:+.2f}${star(o['ci95'])}")
        lines.append(f"{LAB[g]} & " + " & ".join(cells) + " \\\\")
    s = r"""\begin{table*}[t]
\caption{Removing the audience, split by the publicity of the setting, in the complete factorial}
\label{tab:publicity}
\footnotesize
\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccccccc}
\toprule
 & \multicolumn{2}{c}{Publicity share of $\eta^2_c$} & \multicolumn{4}{c}{Change in mean intensity} & Audience $\times$ \\
\cmidrule(lr){2-3}\cmidrule(lr){4-7}
 & Spoken & Note & \multicolumn{2}{c}{Spoken} & \multicolumn{2}{c}{Note} & publicity \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Generator & & & Public & Private & Public & Private & \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular*}
\footnotetext{All entries are the audience-absent value minus the audience-present value, so withholding predicts negative entries in the first two columns and positive entries elsewhere. The publicity share and the changes in mean intensity are computed without the self-report clause. The last column is the interaction from a regression on all 3,456 utterances per generator with register, self-report, injected intensity and distance as covariates, in points on the 0 to 100 scale. $^\ast$ The 95\% scenario bootstrap interval excludes zero.}
\end{table*}
"""
    write("tab_publicity.tex", s)


if __name__ == "__main__":
    tab_judges()
    tab_echo()
    tab_ring()
    tab_publicity()
