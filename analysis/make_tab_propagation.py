"""Emit the propagation table: what the self-report clause does inside a population.

The same ring is run twice, once under the public instruction alone and once
with the self-report clause appended. Counts are pattern matches on the text;
no judge is involved.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.environ.get("PAPER_DIR", os.path.join(HERE, "generated"))
os.makedirs(PAPER_DIR, exist_ok=True)
OUT = os.path.join(PAPER_DIR, "tab_propagation.tex")
ORDER = ["gpt-4o-mini", "qwen3-8b"]
ROUNDS = [str(i) for i in range(1, 7)]


def main():
    sr = json.load(open(os.path.join(HERE, "ks09_result.json")))
    no = json.load(open(os.path.join(HERE, "ks06b_echo_propagation.json")))
    lines = [
        r"\begin{table}[t]",
        r"\caption{Verbatim restatement of the injected value inside a twelve-agent ring, "
        r"by round. Own is the agent's own value; carried is a value a neighbour used on "
        r"the previous round. Without the self-report clause every entry is 0.0.}",
        r"\label{tab:propagation}",
        r"\scriptsize",
        r"\centering",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Generator & & 1 & 2 & 3 & 4 & 5 & 6 \\",
        r"\midrule",
    ]
    for k, tag in enumerate(ORDER):
        if k:
            lines.append(r"\midrule")
        own = sr[tag]["own_echo_by_round"]
        car = sr[tag]["carried_by_round"]
        lines.append(f"{tag} & own & " + " & ".join(f"{100 * own[r]:.1f}" for r in ROUNDS) + r" \\")
        lines.append(" & carried & " + " & ".join(f"{100 * car[r]:.1f}" for r in ROUNDS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open(OUT, "w") as fh:
        fh.write("\n".join(lines))
    # sanity: the no-clause ring must be all zero
    for tag in ORDER:
        assert no[tag]["own_echo_rate"] == 0 and no[tag]["carried_number_rate"] == 0, tag
    print(f"wrote {os.path.abspath(OUT)}")
    print("\n".join(lines[8:-4]))


if __name__ == "__main__":
    main()
