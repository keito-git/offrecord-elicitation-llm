"""
Check every number asserted in the paper body against the result files.

The tables are generated from the result JSON and so cannot drift, but numbers
written into prose can and did. Two rounds of review found claims in the body
that the paper's own tables contradicted, including a non-overlap claim that
was false for all four generators and an echo rate quoted from the single
lowest generator. This script re-derives each such number from the result
files and fails loudly on a mismatch, so that a drifted claim is caught at
build time rather than by a reviewer.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER_DIR = os.environ.get("PAPER_DIR",
                          os.path.abspath(os.path.join(HERE, "..", "paper", "en")))
PAPER = os.path.join(PAPER_DIR, "sections")


def load(name):
    with open(os.path.join(HERE, name)) as fh:
        return json.load(fh)


PAPER_ROOT = PAPER_DIR


def body():
    """Everything that actually reaches the PDF, tables included.

    An earlier version read only the section files. Tables had been pasted
    into a section rather than included from the generated file, so
    regenerating the tables left stale numbers in the compiled paper while
    every prose check still passed. Reading the included table files as well
    closes that gap.
    """
    text = ""
    for f in sorted(os.listdir(PAPER)):
        if f.endswith(".tex"):
            text += open(os.path.join(PAPER, f)).read() + "\n"
    for f in sorted(os.listdir(PAPER_ROOT)):
        if f.startswith("tab_") and f.endswith(".tex"):
            text += open(os.path.join(PAPER_ROOT, f)).read() + "\n"
    return text


def main():
    dec = load("ks02c_decomposition.json")
    echo = load("ks02b_echo_control.json")
    col = load("ks02e_collapse.json")
    txt = body()
    fails, checks = [], 0

    def check(label, ok, detail):
        nonlocal checks
        checks += 1
        if not ok:
            fails.append(f"{label}: {detail}")

    # 1. no surviving claim that the marginal intervals fail to overlap
    check("CI-overlap claim removed",
          "do not overlap" not in txt and "did not overlap" not in txt,
          "the body still claims non-overlapping confidence intervals; "
          "the intervals overlap for all four generators")

    # 2. collapse range quoted in prose matches the computed ratios
    ratios = [dec[m]["context_collapse_ratio"] for m in dec if "context_collapse_ratio" in dec[m]]
    lo, hi = min(ratios), max(ratios)
    for pat in re.findall(r"([0-9]\.[0-9]) to ([0-9]{1,2}\.[0-9])", txt):
        a, b = float(pat[0]), float(pat[1])
        if abs(a - lo) < 0.05 or abs(b - hi) < 0.05:
            check("collapse range", abs(a - lo) < 0.05 and abs(b - hi) < 0.05,
                  f"prose says {a}-{b}, computed {lo:.1f}-{hi:.1f}")

    # 3. echo rates quoted for the bare private channel must be the pooled value
    #    or an explicit per-generator list, never the minimum alone
    m = re.search(r"bare private channel exhibits an echo rate of ([0-9.]+) per cent", txt)
    check("bare-private echo rate", m is None,
          "the body quotes a single bare-private echo rate; report the pooled "
          "value or the per-generator range instead")

    # 4. private-channel echo range matches the computed rates
    priv = [echo["models"][m_]["private"]["echo_rate"] for m_ in echo["models"]]
    big = sorted(r for r in priv if r > 0.05)
    if big:
        want = (round(min(big) * 100, 1), round(max(big) * 100, 1))
        check("private echo range",
              f"{want[0]:.1f}" in txt or f"{int(want[0])}" in txt,
              f"computed private echo range {want[0]}-{want[1]} per cent not found")

    # 4b. a stale single-generator echo figure must not survive anywhere,
    #     including the discussion, which an earlier version of this script
    #     did not treat as a place where numbers could drift
    check("no stale 0.3 per cent echo", "0.3 per cent" not in txt,
          "an old single-generator echo rate is still printed somewhere")

    # 4c. the gating coefficient is no longer a claim of the paper, so no
    #     count of "measurements" should survive in the prose
    stale_counts = [w for w in ("Three measurements", "Four measurements",
                                "Five measurements") if w in txt]
    check("no stale measurement count", not stale_counts,
          f"the gating table was removed but the prose still says {stale_counts}")

    # 4d. revision artefacts: after the factorial grew from two generators to
    #     four, phrases naming the old count survived in three places. Any
    #     mention of the factorial covering two, or of an effect holding in
    #     "both generators", is now an error.
    ks04n = len([k for k, v in (load("ks04_result.json") or {}).items()
                 if isinstance(v, dict) and "verdict" in v])
    if ks04n:
        stale = [w for w in ("in both generators of the factorial",
                             "the factorial and the ring experiment each cover two",
                             "for two generators, with intervals excluding zero")
                 if w in txt]
        check("no stale generator count", not stale,
              f"the factorial covers {ks04n} generators but the text still says: {stale}")

    # 4e. the echo rate must never be quoted without the fourth generator,
    #     whose rate is an order of magnitude lower than the other three
    bad_echo = ("15 to 22 per cent of utterances against" in txt
                or "15 to 22 per cent against none" in txt)
    check("echo rate names the fourth generator", not bad_echo,
          "an echo range is quoted without the generator that sits at 1.7 per cent")

    # 5. the stratified test must be reported if it is relied on
    if "stratified" in txt.lower():
        check("stratified p", f"{col['_stratified']['p_one_sided']:.4f}"[:5] in txt
              or "0.01" in txt,
              f"stratified p = {col['_stratified']['p_one_sided']:.4f} not found in body")

    # 6a. no table may be pasted into a section; tables must be included, so
    #     that regenerating them actually reaches the paper
    secs = ""
    for f in sorted(os.listdir(PAPER)):
        if f.endswith(".tex"):
            secs += open(os.path.join(PAPER, f)).read() + "\n"
    check("no inline tables in sections", "\\begin{tabular}" not in secs,
          "a section file contains a tabular; move it to a generated tab_*.tex "
          "and include it, or regenerating tables will not reach the paper")

    # 6b. withdrawn measurements must not survive anywhere in the paper
    #     a withheld measurement must be absent from the tables and must not be
    #     reported in prose either; checking only the table label let a
    #     paragraph survive that described results the table no longer held
    withheld_markers = ["Length-controlled", "Compliant subset",
                        "Imposing an identical word-count constraint",
                        "the affected entries are marked accordingly"]
    still = [m for m in withheld_markers if m in txt]
    check("KS-01e withdrawn", not still,
          f"a withheld length-controlled measurement is still printed: {still}")

    #     and if it is withheld, the paper must say so
    check("KS-01e withdrawal stated",
          "withheld rather than reported selectively" in txt,
          "the paper drops the length-controlled measurement without stating why")

    # 7. every generator n reported as 720 must actually be 720
    for gen, chans in dec.items():
        for ch, v in chans.items():
            if isinstance(v, dict) and "n" in v:
                check(f"n {gen}/{ch}", v["n"] in (719, 720),
                      f"n = {v['n']} is neither 720 nor 719")

    # --- checks added after the third review round ---------------------------

    # forced choice: the reported proportion is over judged trials, not pairs
    fc = load("ks01f_result.json")
    check("forced choice n",
          (str(fc["n"]) in txt or f"{fc['n']:,}" in txt) and "1,757" in txt,
          "the paper must distinguish the 1,757 pairs built from the "
          f"{fc['n']} for which the judge returned a choice")
    check("forced choice p_chose_first",
          f"{fc['p_chose_first']:.4f}" in txt,
          f"p_chose_first {fc['p_chose_first']:.4f} is not in the paper")

    # repetitions: the factorial uses three, the asymmetric channels five
    reps = None
    for line in open(os.path.join(HERE, "ks04_factorial.py")):
        m = re.match(r"REPS = (\d+)", line)
        if m:
            reps = int(m.group(1))
    check("factorial reps stated",
          reps == 3 and ("three for each cell of the factorial" in txt
                         or "three for each factorial cell" in txt),
          f"ks04_factorial.py uses REPS = {reps}; the paper must not claim five")

    # interaction: the effect size must appear next to the p value
    ks04 = load("ks04_result.json")
    inter = {g: v["interaction"]["eta_squared"] for g, v in ks04.items()
             if isinstance(v, dict) and "interaction" in v}
    big = max(inter.values())
    check("interaction eta2 reported",
          f"{big:.4f}" in txt or "0.0031" not in txt,
          f"the interaction effect size {big:.4f} is quoted without its p value")

    # the Monte Carlo standard error had no source and must stay out
    check("unsourced MC SE removed",
          "\\pm 0.005" not in txt and "0.005$" not in txt,
          "the paper reports a Monte Carlo standard error that no result file supports")

    # ring variance share, replacing a pair of standard deviations that read
    # as a contradiction
    vs = load("ks06c_variance_share.json")
    for g, v in vs.items():
        check(f"variance share {g}",
              f"{v['between_scenario_share']:.2f}" in txt,
              f"between-scenario share {v['between_scenario_share']:.3f} for {g} is not stated")

    # echo does not appear in the ring
    prop = load("ks06b_echo_propagation.json")
    check("ring echo zero",
          all(v["own_echo_rate"] == 0 and v["carried_number_rate"] == 0
              for v in prop.values()),
          "the ring echo counts are no longer zero; the paper's claim must change")

    # --- KS-07: register crossed with audience ------------------------------
    ks07 = load("ks07_result.json")
    for g, v in ks07.items():
        if not isinstance(v, dict):
            continue
        for reg in ("spoken", "note"):
            m = v[f"audience_on_ctx_{reg}"]["change"]
            check(f"KS-07 {g}/{reg}", f"{m:+.4f}" in txt or abs(m) < 0.0001,
                  f"contrast {m:+.4f} for {g} under {reg} is not in the paper")
        # KS-07's own interaction test is superseded in the paper by the complete
        # design of KS-08, whose values are checked below; only the contrasts from
        # KS-07 must still appear.

    # the registered verdict must be honoured: a significant reduction exists,
    # so the unconditional claim must not appear
    sig_neg = [g for g, v in ks07.items() if isinstance(v, dict)
               and v["audience_on_ctx_note"]["ci95"][1] < 0]
    check("KS-07 verdict honoured",
          (not sig_neg) or ("withdrawn" in txt and "recoverable" in txt),
          f"a reduction is established for {sig_neg}; the paper must withdraw the "
          "unconditional claim rather than repeat it")

    # --- second review round -------------------------------------------------

    # the four generators come from four developers, not three
    check("model family count",
          "three model families" not in txt and "three families" not in txt,
          "the paper still says three model families; the four generators come from four")

    # significance marking must be renderable: \textbf does not bold math digits
    for f in sorted(os.listdir(PAPER_ROOT)):
        if f.startswith("tab_") and f.endswith(".tex"):
            t = open(os.path.join(PAPER_ROOT, f)).read()
            check(f"no math-mode bold in {f}",
                  "\\textbf{$" not in t,
                  "\\textbf around mathematics does not render; use $^\\ast$")

    # the interaction power claim had no source and must stay out
    check("interaction power claim removed",
          "rejects in every replicate" not in txt and "power 1.000" not in txt,
          "the paper claims an interaction power no result file supports")

    # the ring echo result must name both conditions, since the zero count alone
    # is a consequence of the clause being absent
    check("ring echo scoped",
          "self-report clause is absent" in txt or "without the clause" in txt,
          "the zero echo count must be attributed to the clause being absent")

    # KS-09: the propagation numbers must match the result file
    prop = load("ks09_result.json")
    for g, v in prop.items():
        first = 100 * v["own_echo_by_round"]["1"]
        last = 100 * v["own_echo_by_round"]["6"]
        check(f"KS-09 own echo {g}",
              f"{first:.1f}" in txt and f"{last:.1f}" in txt,
              f"own echo for {g} runs {first:.1f} to {last:.1f} per cent; "
              "the paper does not state both")
        check(f"KS-09 verdict {g}",
              v["own_echo_rate"] > 0.05,
              "the registered verdict assumed echo occurs; it does not")

    # --- KS-08 and KS-10 -----------------------------------------------------
    ks08 = load("ks08_result.json")
    sc = load("ks08_scales.json")
    # a three-way term counts as established only if it survives the larger run
    est = [g for g in sc
           if sc[g]["three_way_stability"]["big"]["ci95"][0] > 0
           or sc[g]["three_way_stability"]["big"]["ci95"][1] < 0]
    word = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four"}[len(est)]
    # the paper may phrase the count either way, but it must state the count
    phrasings = (f"established in {word}",
                 f"excludes zero in {word} generator")
    check("three-way count", any(ph in txt for ph in phrasings),
          f"the three-way term survives the larger run for {est}; the paper must say how many")
    for g in est:
        m = sc[g]["three_way"]["plug_in"]
        check(f"three-way value {g}", f"{m:+.4f}" in txt,
              f"three-way term {m:+.4f} for {g} is not in the paper")
    # a term that turns on the bootstrap size must not be claimed
    turns = [g for g in sc
             if ((sc[g]["three_way"]["ci95"][0] > 0 or sc[g]["three_way"]["ci95"][1] < 0)
                 and g not in est)]
    check("unstable three-way not claimed",
          (not turns) or "not at thirty thousand" in txt or "but not at thirty thousand" in txt,
          f"the three-way term for {turns} excludes zero only at the smaller bootstrap; "
          "the paper must disclose that it is not counted")
    check("both scales reported",
          "on judged intensity" in txt and "context main effect" in txt,
          "the interactions are computed on two scales; the paper must name both")

    bonf = 0.05 / 4
    for k, label in (("aud_x_rep", "self-report clause in"), ("aud_x_reg", "register in")):
        n = sum(1 for g, v in ks08.items() if isinstance(v, dict)
                and v[k][ "p_one_sided"] < bonf)
        word = {1: "one", 2: "two", 3: "three", 4: "four"}[n]
        check(f"Bonferroni count {k}", f"{label} {word}" in txt,
              f"{k} survives Bonferroni in {n} generators; the paper does not state it")

    ks10 = load("ks10_result.json")
    red = [(g, r) for g, v in ks10.items() if isinstance(v, dict) for r in ("spoken", "note")
           if v[f"audience_on_ctx_{r}"]["ci95"][1] < 0]
    check("third domain result",
          (not red) and ("no interval excludes zero" in txt or "third emotion domain" in txt),
          f"sadness shows established reductions for {red}; the paper claims none")

    print(f"{checks} checks run, {len(fails)} failed")
    for f in fails:
        print(f"  FAIL  {f}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
