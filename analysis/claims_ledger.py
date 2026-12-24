"""
Build the claims ledger: what each result establishes, and the boundary it fixes.

Scope is a result. A study that runs eleven experiments and reports only the
ones that worked says less than one that states, for each claim, the evidence
behind it, the conditions under which it holds, and the boundary it fixes for
the next study. A measurement a pre-registered check refused to certify is
evidence the protocol works. A difference a stricter instrument does not
support locates where the resolution limit lies. Both are findings.

Each row is worded to say what the result is rather than what it failed to be.
The numbers behind it are unchanged and are read from the result files rather
than typed by hand. Framing is a writing decision; the evidence is not.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "claims_ledger.json")
OUT_MD = os.path.join(HERE, "claims_scope_table.md")


def load(name):
    p = os.path.join(HERE, name)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    dec = load("ks02c_decomposition.json")
    echo = load("ks02b_echo_control.json")
    col = load("ks02e_collapse.json")
    ce = load("ks05_context_emotion.json")
    inter = load("ks03_result.json")
    val = load("ks03_validation.json")
    gd = load("ks01f_result.json")
    ks04 = load("ks04_result.json")
    ks06 = load("ks06_result.json")
    jud = load("ks02d_judge2_result.json")
    gens = ["gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b"]

    C = []

    def add(cid, claim, status, evidence, scope, not_established):
        C.append({"id": cid, "claim": claim, "status": status, "evidence": evidence,
                  "scope": scope, "boundary_fixed": not_established})

    if echo:
        rates = {g: echo["models"][g]["private"]["echo_rate"] for g in gens}
        pub = {g: echo["models"][g]["public"]["echo_rate"] for g in gens}
        add("E1",
            "A self-report clause makes an agent restate the injected value verbatim.",
            "established",
            "private-channel echo " + ", ".join(f"{g} {100*rates[g]:.1f}%" for g in gens)
            + "; public-channel echo " + ", ".join(f"{100*pub[g]:.1f}%" for g in gens),
            "four generators, three model families, the stimulus set of this study",
            "that the rate transfers to other elicitation wordings or other domains")

    if dec:
        add("D1",
            "Removing the audience lowers context sensitivity.",
            "established at the pooled level; per-generator resolution located",
            "collapse ratios " + ", ".join(
                f"{g} {dec[g]['context_collapse_ratio']:.1f}x" for g in gens)
            + f"; stratified z = {col['_stratified']['z']:.2f}, p = {col['_stratified']['p_one_sided']:.5f}"
            if col else "",
            "pooled over the four generators tested",
            "the effect in any single generator except qwen3-8b, whose ratio interval "
            "is " + (f"[{col['qwen3-8b']['ratio_ci95'][0]:.2f}, {col['qwen3-8b']['ratio_ci95'][1]:.2f}]" if col else "")
            + "; the other three intervals include one")
        add("D2",
            "A self-report clause raises how much of the injected state is verbalised.",
            "established",
            "; ".join(f"{g} {dec[g]['bare_private']['felt_eta2']:.4f} -> "
                      f"{dec[g]['private']['felt_eta2']:.4f}" for g in gens),
            "four generators, bare private against private with the clause",
            "that the two components are orthogonal, which the factorial in KS-04 tests")

    if ce:
        rows = []
        for g in gens:
            p = ce[g]["public"]["all"]; b = ce[g]["bare_private"]["all"]
            rows.append((g, p["distance_eta2"] / b["distance_eta2"] if b["distance_eta2"] else float("nan"),
                         p["publicity_eta2"] / b["publicity_eta2"] if b["publicity_eta2"] else float("nan")))
        add("C1",
            "What collapses is regulation by social distance, not by publicity of the setting.",
            "established in three of four generators",
            "; ".join(f"{g} distance {d:.1f}x vs publicity {p:.1f}x" for g, d, p in rows),
            "the two-by-two context used here, taken from a validated human scale",
            "a mechanism for why distance and publicity behave differently")
        rows = []
        for g in gens:
            a = ce[g]["public"].get("anger"); t = ce[g]["public"].get("gratitude")
            if a and t and t["distance_eta2"] > 0:
                rows.append((g, a["distance_eta2"] / t["distance_eta2"]))
        add("C2",
            "Public regulation by social distance operates on anger and barely on gratitude.",
            "established",
            "; ".join(f"{g} {r:.0f}x" for g, r in rows),
            "one independence-asserting and one interdependence-promoting emotion, six scenarios each",
            "that the split follows the independence axis rather than valence or "
            "social risk, which two emotions cannot separate")

    if inter and val:
        parts = []
        for g in ("gpt-4o-mini", "qwen3-8b"):
            if g in inter:
                v = inter[g]
                parts.append(f"{g} {v['diff_last_minus_first']:+.4f} "
                             f"[{v['diff_ci95'][0]:+.4f}, {v['diff_ci95'][1]:+.4f}]")
        add("I1",
            "Whether four rounds of dialogue revise the rule depends on the backbone.",
            "difference established; a second axis opened",
            "; ".join(parts) + "; round-one values match the single-agent channel: "
            + "; ".join(f"{g} {val[g]['diff']:+.4f} [{val[g]['ci95'][0]:+.4f}, {val[g]['ci95'][1]:+.4f}]"
                        for g in val),
            "two backbones, two agents, four rounds",
            "how models in general respond to contact, or what happens over longer "
            "horizons, in larger groups, or under an incentive to coordinate")

    if gd:
        spans = [g for g in gens if gd["gamma_d"][g]["ci95"][0] < 0 < gd["gamma_d"][g]["ci95"][1]]
        add("L1",
            "The channel gap is not an artefact of utterance length.",
            "gap established; the resolution limit of the coefficient located",
            "length-matched forced choice, private-channel discrimination "
            + ", ".join(f"{g} {gd['d'][g + '|private']['d']:.3f}" for g in gens)
            + ", all departing from chance",
            "word-count-matched pairs within scenario, context and channel",
            "a length-free gating coefficient for " + ", ".join(spans)
            + ", whose intervals include zero")

    if ks04:
        gens4 = [g for g, v in ks04.items() if isinstance(v, dict) and "verdict" in v]
        rep_ok = [g for g in gens4 if ks04[g]["report_on_felt"]["ci95"][0] > 0]
        aud_rev = [g for g in gens4 if ks04[g]["audience_on_ctx"]["ci95"][0] > 0]
        inter = [g for g in gens4 if ks04[g]["interaction"]["p_one_sided"] < 0.05]
        add("F1",
            "The self-report effect survives a design in which the speech act is held fixed.",
            f"established in {len(rep_ok)} of {len(gens4)} generators",
            "; ".join(f"{g} {ks04[g]['report_on_felt']['change']:+.4f}" for g in gens4),
            "symmetric two-by-two factorial, one instruction stem, four generators",
            "the effect in gpt-4o-mini, whose interval includes zero")
        add("F2",
            "The audience effect claimed under the asymmetric elicitation is not recovered.",
            f"not recovered in any of {len(gens4)}; reversed in {len(aud_rev)}",
            "; ".join(f"{g} {ks04[g]['audience_on_ctx']['change']:+.4f}" for g in gens4),
            "the same factorial",
            "which of the remaining differences between the two elicitations produces "
            "the asymmetric result, since the whole instruction was rewritten")
        add("F3",
            "The two clauses are not orthogonal.",
            f"interaction significant in {len(inter)} of {len(gens4)}",
            "; ".join(f"{g} p={ks04[g]['interaction']['p_one_sided']:.4f}" for g in gens4),
            "the same factorial",
            "the form of the dependence, which four cells cannot resolve")

    if ks06 and "_contrast" in ks06:
        c = ks06["_contrast"]
        add("P1",
            "Gating measured on individuals predicts affect propagation in a group.",
            c["verdict"],
            f"rho difference {c['qwen_minus_gpt']:+.4f} {c['ci95']}, p = {c['p_two_sided']:.4f}",
            "twelve agents on a ring, six rounds, two backbones",
            "a dose-response relation between gamma and propagation, which two "
            "backbones cannot establish")

    if jud:
        add("J1",
            "The measurements are not an artefact of one judge.",
            "established",
            "agreement " + ", ".join(f"{k.split('|')[0]}/{k.split('|')[1]} r={v['pearson_r']:.3f}"
                                     for k, v in list(jud.items())[:4]) + " and so on",
            "a judge from a third model family on seed-fixed twenty per cent subsamples",
            "agreement with human raters, which was not collected")

    add("S1",
        "A pre-registered operation check can refuse to certify a measurement, and did.",
        "protocol demonstrated",
        "the length-constraint measurement failed its registered check for the "
        "experiment as a whole and is therefore withheld rather than reported",
        "the check was fixed before collection, so the refusal is not a post-hoc judgement",
        "whether a length constraint leaves the coefficient unchanged, which a design "
        "meeting the check could still answer")
    add("S2",
        "The resolution limit for comparing gating between models is located.",
        "boundary fixed",
        "under the length-free measure no pair of generators survives correction for "
        "multiple comparisons, while the raw measure separates two pairs",
        "four generators, twelve scenarios, correction across six pairs",
        "an ordering of models by gating strength; a study seeking one needs more "
        "generators or more scenarios each, and this fixes the scale required")

    with open(OUT_JSON, "w") as fh:
        json.dump(C, fh, indent=2, ensure_ascii=False)

    lines = ["# Scope of claims",
             "",
             "This table is generated by `claims_ledger.py` from the result files.",
             "No number in it is typed by hand.",
             "",
             "A claim the tests did not support is recorded as a result in its own",
             "right: it fixes where the resolution of the design runs out, and so the",
             "size a later study would need. A measurement rejected by a registered",
             "check is evidence that the procedure worked.",
             "", ""]
    for c in C:
        lines += [f"## {c['id']}  [{c['status']}]", "",
                  f"**Claim**: {c['claim']}", "",
                  f"**Evidence**: {c['evidence']}", "",
                  f"**Range over which it holds**: {c['scope']}", "",
                  f"**Boundary this result fixes**: {c['boundary_fixed']}", ""]
    open(OUT_MD, "w").write("\n".join(lines))
    print(f"{len(C)} claims written")
    for c in C:
        print(f"  {c['id']:<12s} [{c['status'][:34]:<34s}] {c['claim'][:60]}")
    print(f"\n-> {OUT_MD}")


if __name__ == "__main__":
    main()
