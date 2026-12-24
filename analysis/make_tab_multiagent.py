"""Emit one table for both multiagent measurements.

External review noted that the dialogue table and the ring table each held two
rows, which is thin for a standalone table and splits one message across two.
The two share their generators and their unit, so they are printed together:
what four rounds of contact do to context sensitivity, and what carries between
neighbours on a ring.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.environ.get("PAPER_DIR", os.path.join(HERE, "generated"))
os.makedirs(PAPER_DIR, exist_ok=True)
OUT = os.path.join(PAPER_DIR, "tab_multiagent.tex")
ORDER = ["gpt-4o-mini", "qwen3-8b"]


def main():
    it = json.load(open(os.path.join(HERE, "ks03_result.json")))
    po = json.load(open(os.path.join(HERE, "ks06_result.json")))
    lines = [
        r"\begin{table}[t]",
        r"\caption{Context sensitivity across a four-round dialogue, and propagation on a "
        r"twelve-agent ring. Scenario and round are removed before the correlation.}",
r"\label{tab:multiagent}",
        r"\scriptsize",
        r"\centering",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"\multicolumn{4}{l}{\emph{Four-round dialogue}} \\",
        r"Generator & round 1 & round 4 & difference [95\% CI] \\",
        r"\midrule",
    ]
    for tag in ORDER:
        a = it[tag]
        r1, r4 = a["ctx_eta2_round1"], a["ctx_eta2_last"]
        d, (dlo, dhi) = a["diff_last_minus_first"], a["diff_ci95"]
        lines.append(f"{tag} & {r1:.4f} & {r4:.4f} & "
                     f"${d:+.4f}$ $[{dlo:+.4f}, {dhi:+.4f}]$ \\\\")
    lines += [
        r"\midrule",
        r"\multicolumn{4}{l}{\emph{Twelve-agent ring}} \\",
        r"Generator & $\rho$ & 95\% CI & \\",
        r"\midrule",
    ]
    for tag in ORDER:
        b_ = po[tag]
        rho, (lo, hi) = b_["rho"], b_["rho_ci95"]
        lines.append(f"{tag} & {rho:.4f} & $[{lo:+.4f}, {hi:+.4f}]$ & \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(OUT, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {os.path.abspath(OUT)}")
    print("\n".join(lines[8:-4]))


if __name__ == "__main__":
    main()
