"""Emit the echo-contamination table.

Restatement of the injected intensity is counted from the utterance text by
pattern match, so the echo rate passes through no judge. The table pairs it
with the private-state effect recomputed on the utterances that survive the
exclusion, which is what decides whether the effect is carried by the echo.
A generator whose remaining effect falls below the smallest this design
detects is recorded as undecidable rather than as holding or failing.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.environ.get("PAPER_DIR", os.path.join(HERE, "generated"))
os.makedirs(PAPER_DIR, exist_ok=True)
ECHO = os.path.join(HERE, "ks02b_echo_control.json")
OUT = os.path.join(PAPER_DIR, "tab_echo.tex")
ORDER = ["gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b"]


def main():
    d = json.load(open(ECHO))
    m = d["models"]
    lines = [
        r"\begin{table}[t]",
        r"\caption{Verbatim restatement of the injected intensity, and the "
        r"private-state effect once those utterances are excluded. Undecidable "
        r"means the remaining effect falls below the smallest this design detects.}",
        r"\label{tab:echo}",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Echo rate} & \multicolumn{3}{c}{Private channel $\eta^2_f$} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
        r"Generator & public & private & raw & no echo & verdict \\",
        r"\midrule",
    ]
    for g in ORDER:
        pub, pri = m[g]["public"], m[g]["private"]
        lines.append(
            f"{g} & {pub['echo_rate'] * 100:.1f}\\% & {pri['echo_rate'] * 100:.1f}\\% "
            f"& {pri['felt_eta2_raw']:.4f} & {pri['felt_eta2_no_echo']:.4f} "
            f"& {pri['verdict']} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(OUT, "w").write("\n".join(lines))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
