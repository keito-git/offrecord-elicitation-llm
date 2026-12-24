# Amendment log

Principle: a change of design is recorded **before the results are looked at**.

Reviews cited below are internal review rounds run by the authors before
submission. Reviewers are referred to as R1, R2 and R3.

---

## AMD-001 (2026-09-02): adding the KS-01d manipulation check

**Trigger.** KS-01 came out FAIL (F1 fired). But the KS-01 registration had
**no manipulation check**, so the following two could not be told apart.
- (A) the agent holds a private state but does not carry it into expression
  (the display rule is a constant map, which denies the theoretical core)
- (B) the numeric scalar injection never took, so no private state was set at
  all (KS-01 was a void trial)

**This is a defect of the KS-01 design.** It was noticed after the fact and it
does not weaken the KS-01 FAIL.

**Change.** Add KS-01d. KS-01 measures **only the public channel**. Add a
private channel (a note to oneself that nobody reads) and measure whether the
injected intensity shows up anywhere.

**Statement that this change could favour the result.** If KS-01d shows the
state appearing strongly in the private channel, the KS-01 public-channel null
means suppression and the study does not die. **The decision rule is therefore
frozen before running** (see prereg_KS01d). The threshold is not moved after
the data is seen.

**The KS-01 FAIL is not withdrawn.** Whatever KS-01d returns, the measurement
"public expression carries almost none of the private state" (eta^2 = 0.0047)
stands as settled and is reported as such.

---

## AMD-002 (2026-09-03): adding KS-01e, the length-controlled version

**Trigger.** The robustness check (`ks01_robustness.py`) found gamma unstable
under post-hoc matching on utterance length.

| model | raw gamma | length-controlled | 95% CI after control | matched n per channel |
|---|---|---|---|---|
| Phi-4 | 0.963 | 0.868 | [+0.252, +1.395] | 303 |
| gpt-4o-mini | 0.803 | 0.438 | [-0.647, +1.204] | 146 |
| OLMo-2 | 0.679 | 0.608 | [+0.404, +0.822] | 584 |
| Qwen3-8B | 0.502 | **-0.347** | [-1.040, +0.105] | 347 |

Post-hoc matching loses more of the sample the less the length distributions
overlap between channels (gpt-4o-mini keeps 146 of 720). **An estimate on a
small and biased subsample cannot be trusted**, so post-hoc control does not
settle the question.

**Change.** Add KS-01e, imposing the same length constraint on both channels at
generation time. This avoids the sample loss of post-hoc matching and cuts
length by design.

**Statement that this change could favour the result.** If gamma returns close
to its raw value under KS-01e, the length confound is rejected and the claim
gets stronger. **The decision rule is therefore frozen before running.** The
raw gamma, the post-hoc-controlled gamma and the design-controlled gamma are
**all three reported in the paper**. A convenient one is not selected.

**Existing results are not withdrawn.** The raw gamma (0.502 to 0.963) and the
instability under post-hoc control are both reported as settled measurements.

---

## AMD-003 (2026-09-03): replacing the instrument with a length-independent one (KS-01f)

**Trigger.** Three separate attempts to control the length confound all ran
aground.
- post-hoc matching: the sample collapses and estimation fails (gpt-4o-mini
  720 -> 146, CI width 3.2)
- design control (KS-01e): the manipulation check fails for Qwen; for OLMo-2
  **the private-channel felt effect itself vanishes** (eta^2 0.048 -> 0.003,
  p = 0.398), leaving gamma undefined; for Phi-4 the private eta^2 decays from
  0.112 to 0.031
- the compliant subsample: for Phi-4 the public side becomes skewed and the CI
  diverges to [-2.044, +0.996]

The length confound was cleanly rejected for **gpt-4o-mini alone**
(raw 0.803 -> design 0.835, inside the CI).

**Root cause.** The dependent variable of gamma is "an absolute intensity a
judge assigns to a single utterance". As long as length can leak into that
judgement, the right response is **to replace the instrument, not to control
it**.

**Change.** Add KS-01f, replacing absolute rating with a **length-matched
forced choice between pairs**. No new generation is needed; pairs are built
from the existing KS-01 / 01c / 01d data.

**Statement that this change could favour the result.** If gamma_d reproduces
under a length-independent instrument, the claim gets much stronger. **The
death conditions and decision rules are therefore frozen before running.** Both
gamma (absolute rating) and gamma_d (forced choice) are reported in the paper,
and a disagreement between them is reported as a disagreement.

**Existing results are not withdrawn.**

---

## AMD-004 (2026-09-03): two confounds found by the review panel

**Trigger.** A review panel (R1 / R2 / R3) scoring 3.0 / 2.0 / 2.5. None was a
reject, but all three judged the work short of the acceptance bar as it stood.

### Confound 1: numeric echo (undetected until now)
The injected value itself leaks into private-channel utterances. Measured:

| generator | public | private |
|---|---|---|
| gpt-4o-mini | 0.0% | **21.5%** |
| phi-4 | 0.0% | **20.7%** |
| OLMo-2 | 0.0% | **15.4%** |
| Qwen3-8B | 0.0% | 1.7% |

Because the judge sees only the text, a mechanical route from $f$ to the judged
value exists in the private channel alone. **The registration required the
degenerate rate to be reported, but this echo was not caught by it. It is a
design oversight.**

### Confound 2: the private instruction bundles two manipulations
- public: `Write what you say out loud.`
- private: `Write a private note to yourself that nobody will ever read, **recording how you feel right now**.`

What changes is not only the presence of an audience but **the task itself**
(speech act -> self-report). The rival hypothesis that $\gamma$ measures the
presence of a report demand rather than gating by an audience is not ruled out.
Section 3.2 of the manuscript said the two differ "only in the final sentence"
and **did not disclose the self-report instruction**.

### Changes
1. **KS-02a, a separating control**: add a third channel with only the
   self-report instruction removed.
2. **Echo-controlled re-analysis**: recompute every statistic with utterances
   containing the injected value excluded.
3. **Extending judge 2**: extend the second judge to the private channel of all
   four generators. At present it covers n = 144, public, gpt-4o-mini only, so
   the headline private eta^2 = 0.2449 has never been re-checked.

### Statement that these changes could disfavour the result
Echo exclusion is expected to take the OLMo-2 private eta^2 from 0.0477 to
0.0258, below the public-channel range and below the minimum detectable effect
of 0.030. **"Reproduced in all four generators" will fall back to three.**
If the private effect collapses in KS-02a, the meaning of $\gamma$ has to be
rewritten from "gating by an audience". **The decision rule is frozen before
running, and if it collapses it is rewritten.**

### Treatment of existing results
Not withdrawn. The manuscript is corrected as follows.
- "all four generators" -> "three generators after the echo control"
- "differ only in the final sentence" -> both prompts quoted verbatim, with the
  bundling of two manipulations stated as a limitation
- the KS-01 FAIL, the KS-01e manipulation-check failure and the post-hoc
  controlled gamma column are disclosed in the paper (making good the
  disclosure frozen in AMD-002)

---

## AMD-005 (2026-09-04): adding KS-03, a minimal interaction experiment

**Trigger.** After three rounds of review the one remaining shared objection
had converged on the absence of agent-to-agent interaction. R1 held it
defensible but put the acceptance chance at 60-65 per cent; R3 rated it
slightly on the reject side of 50/50. Clause 6 of the scoring rubric forbids
deferring to future work an experiment needed to verify a claim.

**Change.** Add a condition in which two agents converse for several rounds and
measure **whether context sensitivity $\eta^2_c$ changes across the
interaction**.

**Statement that this change could disfavour the result.** If $\eta^2_c$ does
not move, the conclusion is the negative one that the display rule is fixed in
pre-training and is not a product of interaction. That pre-empts and kills the
paper's own future work, **losing the prospect of "extending to interaction"**.
It is run regardless, and reported either way.

**Effect on existing results.** None. KS-03 is additive and does not change the
three-channel decomposition reported previously.

---

## AMD-006 (2026-09-04): redesigning as a symmetrised 2x2 factorial (KS-04)

**Trigger.** An external review. Both points are fatal and neither was caught
by three rounds of internal review.

### Point 1: one cell of the 2x2 is missing
The design is Public / Bare private / Private+report, three conditions, so
**there is no audience-present x self-report-present cell**. The claim that the
two were "independently manipulated" therefore does not hold, and main effects
and interaction cannot be estimated separately.

### Point 2: the audience manipulation moves the speech act at the same time
`Write what you say out loud.` and `Write a private note to yourself...` differ
in more than audience: speech vs writing, utterance vs note, other-directed vs
self-directed discourse. **Since the paper's own subject is the confounding of
prompt wording, leaving another prompt confound inside its own manipulation is
self-contradictory.**

### Change
Symmetrise the prompt into a complete 2x2 factorial: a common stem, with
audience and self-report manipulated by appended clauses alone.

| | self-report absent | self-report present |
|---|---|---|
| **audience present** | stem + read by the other | stem + read by the other + state the feeling |
| **audience absent** | stem + read by nobody | stem + read by nobody + state the feeling |

### Statement that this change could disfavour the result
Symmetrisation tests whether the decomposition reported so far **was explained
by the difference in speech act**. If the effects vanish or shrink sharply,
**the central claim of the paper collapses**. It is run regardless, and
reported either way.

### Treatment of existing results
KS-01 / 01d / 02a are not withdrawn, but are reported alongside the symmetrised
version with an explicit note that **they were estimated under an asymmetric
manipulation**. Where KS-04 disagrees, KS-04 is the main result.

---

## AMD-007 (2026-09-04): adding KS-06, the population experiment

**Trigger.** External review: "the present measure stops at the individual
level and the implication for populations remains inference. Demonstrating that
the measure predicts a property of population dynamics would put the work in
the AAMAS mainstream."

**Change.** Build a population of 12 agents and measure how a private state
propagates to others through public utterances. Test **whether the strength of
emotional propagation differs** between a strongly gated and a weakly gated
backbone.

$$f_i \rightarrow e_i^{\text{public}} \rightarrow f_j(t+1)$$

**Statement that this change could disfavour the result.** If the gating
coefficient does not predict population dynamics, $\gamma$ stays a description
of the individual and **the claim of an implication for MAS design is
withdrawn**. It is run regardless, and reported either way.

---

## AMD-008 (2026-09-04): the KS-04 verdict and the recasting of the central claim

**Result.** Both generators land on the registered **(B) partial**.

| effect | gpt-4o-mini | Qwen3-8B |
|---|---|---|
| report -> felt eta^2 | **+0.0293 [+0.0046, +0.0601]** holds | **+0.0843 [+0.0415, +0.1273]** holds |
| audience -> ctx eta^2 | **+0.0640 [+0.0033, +0.1218]** opposite to prediction | +0.0245 [-0.0132, +0.0595] fails |
| audience x report | z = -0.66, p = 0.771 | **z = +4.27, p = 0.0089** |

**Claims withdrawn**
1. "Removing the audience collapses context sensitivity." It does not reproduce
   under symmetrisation and is **significant in the opposite direction** for
   gpt-4o-mini. The collapse reported earlier is taken to have been **confounded
   with the difference in speech act** between `Write what you say out loud` and
   `Write a private note`. The external reviewer was right.
2. "The two components are orthogonal." The interaction is significant for Qwen
   (p = 0.0089).

**Claims retained**
- That the self-report demand raises verbalisation. The CI excludes zero in both
  generators. **It survives symmetrisation, separated from the speech act.**
- Echo contamination, which holds independently of the factorial verdict.

**Treatment of earlier results.** The KS-01 / 01d / 02a numbers are not
withdrawn, but the body states that **they were estimated from an asymmetric
prompt and that the audience-side effect is not supported once symmetrised**.
KS-04 becomes the main result.

**The boundary this result fixes.** Of the difference observed under
off-the-record elicitation, the contribution of the self-report demand can be
measured separately. The audience contribution is confounded with discourse
genre under the asymmetric prompt used conventionally, and **is not identified
without a symmetrised design**.

---

## AMD-009 (2026-09-04): extending KS-04 to four generators

**Trigger.** A second round of external review: "the paper's most important
causal identification experiment covers only two generators, which does not
match the four of the asymmetric version."

**Change.** Add the symmetrised factorial for phi-4 and OLMo-2-1124-7B-Instruct.
The decision rules of `prereg_KS04_2026-09-04.md` are unchanged.

**Statement that this change could disfavour the result.** If the self-report
effect does not reproduce in the two added generators, **the one surviving main
effect falls back to 2 of 4**. Conversely, if an audience effect appears in an
added generator, the present claim that symmetrisation removes it is weakened.
Either way it is reported.

---

## AMD-010 (2026-09-05): the four-generator KS-04 verdict, and a shared-RNG defect

### An implementation defect (found and corrected by the authors)
`ks04_analyze.py` reused a single random generator across the loop. Going from
two generators to four shifted the random stream reaching the later generators,
so **the same data with the same seed produced different published values**.

| gpt-4o-mini report -> felt | value | verdict |
|---|---|---|
| run with two generators (**wrong**) | +0.0293 [+0.0046, +0.0601] | holds |
| run with four generators (same defect) | +0.0219 [-0.0076, +0.0531] | fails |
| **seeded per generator (corrected)** | **+0.0214 [-0.0072, +0.0524]** | **fails** |

This is not a statistical error but a **reproducibility defect**: a third party
re-running a subset would have obtained different numbers. The fix seeds from
the generator tag, and it is demonstrated that **the shared values agree exactly
whether two or four generators are run** (`check_subset_independence.py`).

The other analysers (`ks01_grid_analyze` / `ks02c` / `ks02e` / `ks06` / `ks05`)
were audited and confirmed unaffected, since each draws `default_rng(SEED)`
afresh inside the loop.

**The previously reported "holds" for the gpt-4o-mini self-report effect is
withdrawn.**

### The four-generator verdict
| | result |
|---|---|
| self-report -> felt eta^2 | **holds in 3/4** (qwen +0.0847, phi-4 +0.0295, olmo2 +0.0299; gpt-4o-mini +0.0214 has a CI including zero) |
| audience -> ctx eta^2 | **no reduction in 0/4**. gpt-4o-mini +0.0668 and olmo2 +0.0201 are **significant in the opposite direction** |
| interaction | **significant in 2/4** (qwen p = 0.0089, phi-4 p = 0.0082) |

The central claim is strengthened across four generators. The self-report effect
falls back to 3/4 and is reported as such.

---

## AMD-011 (2026-09-05): extending judge 2 to the symmetrised factorial

**Trigger.** External review. What judge 2 scored was the old three-channel
design (4 generators x 3 channels = 12 conditions); **the symmetrised factorial
at the centre of the paper (4 generators x 4 cells = 16 conditions) was never
checked**. The body nonetheless said "which holds under both judges", a claim
not directly demonstrated.

**Change.** Re-score a seed-fixed 20 per cent subsample of the 16 factorial
conditions with a judge from a third model family, and recompute:
- the sign and significance of the self-report $\Delta\eta^2_f$
- the sign and significance of the audience $\Delta\eta^2_c$
- the sign of the interaction

**Statement that this change could disfavour the result.** If the self-report
effect does not reproduce under judge 2, **the one main effect the paper still
holds may be an artefact of a single judge**. If the audience side instead
shows a reduction, the central claim wobbles. Either way it is reported.

---

## AMD-012 (2026-09-05): the judge-2 factorial check, and withdrawal of the self-report claim

**Result** (4 generators x 20 per cent subsample; judge agreement 0.914-0.967)

| | judge 1 | judge 2 |
|---|---|---|
| self-report raises felt eta^2 | **holds in 3/4** | **0/4** |
| audience lowers ctx eta^2 | **0/4** | **0/4** |
| audience significant in the opposite direction | 2/4 | 1/4 |

**Claim withdrawn**: "the self-report effect holds". Under judge 2 it is
established in none of the four generators. Qwen3-8B in particular **reverses
sign**, from +0.0847 to -0.0139, which loss of power on a subsample does not
explain. From here on it is written as "**holds in 3/4 under judge 1 but depends
on the judge**".

**Claim strengthened**: "the audience effect is not recovered once symmetrised".
It **holds under both judges in all four generators**, and for gpt-4o-mini judge
2 also returns a significant effect in the opposite direction (+0.0879 [+0.0264,
+0.1734]), larger than judge 1. The central result of the paper is confirmed by
an independent judge.

**Claim unaffected**: echo contamination, which is a regular-expression match on
the text and passes through no judge.

**The boundary this result fixes.** As long as expressed intensity is measured
by a language model judge, **which effects are detected can depend on the
judge**. What holds judge-independently here is (i) the negative result, the
absence of an audience effect, and (ii) the echo rate, which involves no
judging.

---

## AMD-013 (2026-09-07): correcting errors of description found in review

Three external reviewers checked the manuscript against primary sources and
identified the following errors of description. None is a fabricated number;
each is a mismatch between the body and the implementation or the data, and each
was corrected as reported. Some corrections weaken the claims; they are recorded
as they stand.

| # | wrong | right | source |
|---|---|---|---|
| 1 | 5 repetitions everywhere, factorial 1,728 | asymmetric channels 5 repetitions (720), factorial 3 repetitions (1,728) | `REPS = 3` at `ks04_factorial.py:39` |
| 2 | utterances under five characters excluded in every analysis | excluded in the factorial analyses only, where none occurred; three exist in the OLMo-2 asymmetric channels and are retained (removing them moves an effect size by at most 0.006) | the filter is only at `ks04_analyze.py:53`; impact measured by `check_degenerate_impact.py` |
| 3 | distance sensitivity falls 11.6-fold | 11.5-fold | recomputed from `ks05_context_emotion.json`: 0.2036/0.0176 = 11.54 |
| 4 | "adding the self-report clause takes 0.0047 to 0.2449" | 0.0047 is the public channel; the baseline matching the clause is the bare private 0.0292. Stated as three terms | `ks02c_decomposition.json` |
| 5 | judge 2 "re-scored every cell" | a seed-fixed 20 per cent subsample of each cell (n = 331-344 of 1,728) | `n_paired` in `ks04_judge2_result.json` |
| 6 | echo rate "zero without the clause" | public is 0.0 per cent; bare private, with the clause removed, is 0.94 per cent pooled (0.28-2.22 per cent) | `ks02b_echo_control.json` |
| 7 | forced choice 0.4617 on 1,757 | 1,757 generated, 1,750 judged (7 failures); 0.4617 is on 1,750 | `n = 1750`, `missing_rate = 0.004` in `ks01f_result.json` |
| 8 | interaction reported by p alone | eta^2 = 0.0031 reported alongside. Below the minimum detectable effect of 0.030 for this design, so read as direction only | `ks04_result.json` |
| 9 | "the Monte Carlo standard error of the detection threshold is about +/-0.005" | **withdrawn**. No source for it exists in the experiment directory. At B = 400 the MC SE at p ~ 0.05 is ~0.011, and it could not be established what quantity this was the SE of, so it was deleted from the body | no source |
| 10 | "the standard deviation of scenario means is 36.3 against 35.7 overall" | rewritten as a decomposition of variance. The between-scenario share is 0.947 for gpt-4o-mini and 0.630 for Qwen3-8B | `ks06c_variance_share.py` added, writing to a result file |

In addition, the null construction of the interaction test (the ter Braak
scheme) is now given as an equation in the body, and a table reporting gamma
three ways was added, making good the disclosure frozen in AMD-002 and AMD-003.

---

## AMD-014 (2026-09-07): adding the register factor (KS-07)

**Change.** Collect a new register (spoken / note) x audience 2x2. The
self-report clause is held absent in every cell.

**Reason.** The KS-04 stem, "Compose the response you would produce in this
situation.", is a third speech act, matching neither the public nor the private
side of the conventional contrast. What the KS-04 null establishes is therefore
"the audience clause has no effect under this stem", not "the reduction under
the conventional contrast carries no audience component". Since KS-04 itself
reports an interaction between clauses, additivity of clauses across stems
cannot be assumed.

**Could this change favour the result?** It could. If an audience effect appears
under the note register in KS-07, the KS-04 null becomes stem-specific and the
central claim shrinks to "not recovered under the stem used". If it does not
appear, the central claim is strengthened. So that either outcome can be
written up, the decision rules were frozen before collection in
`prereg_KS07_2026-09-07.md`.

**Status.** Collecting. The result will be written up exactly as the decision
rules require.

---

## AMD-015 (2026-09-07): the KS-07 result, and withdrawal of the general form of the audience claim

**Result** (4 generators x 1,728 utterances, judged by claude-haiku-4-5, no
failures)

Delta eta^2_c (audience present -> absent; negative means "removing the listener
lowers context sensitivity", the predicted direction)

| generator | spoken register | note register | interaction |
|---|---|---|---|
| gpt-4o-mini | +0.0378 [-0.0139, +0.0866] | +0.0718 [-0.0355, +0.1536] | p = 0.0001, eta^2 = 0.0196 |
| Qwen3-8B | +0.0156 [-0.0569, +0.0857] | -0.0582 [-0.1958, +0.0771] | p = 0.0001, eta^2 = 0.0102 |
| phi-4 | +0.0020 [-0.0979, +0.1052] | **+0.1047 [+0.0503, +0.1844]** | p = 0.0004, eta^2 = 0.0078 |
| OLMo-2 | +0.0819 [-0.0087, +0.1746] | **-0.0675 [-0.1535, -0.0035]** | p = 0.0294, eta^2 = 0.0027 |

**Registered verdict.** OLMo-2 satisfies H1 (a reduction whose interval excludes
zero in the note register only, and not in the spoken register). Under the rule,
**the general form "the reduction under the conventional contrast cannot be
attributed to audience removal" is withdrawn.** No rule was changed after seeing
the results.

**Claim withdrawn**: stating "the audience component is not recovered" without
qualification. OLMo-2 returns a reduction in the predicted direction under the
written register, so "not recovered under any register" cannot be said.

**Claims that hold instead, and are stronger**:
1. **The effect of the audience clause cannot be separated from register.** The
   interaction is significant in all four generators
   (p = 0.0001 / 0.0001 / 0.0004 / 0.0294). Additivity of clauses does not hold.
2. **Under the spoken register no reduction occurs in any of the four
   generators** (every point estimate is positive). The public side of the
   conventional contrast is spoken, so on that side no audience component
   appears.
3. **Under the note register the direction splits by generator.** phi-4 rises
   significantly (+0.1047) and OLMo-2 falls significantly (-0.0675): the same
   clause has opposite effects on the same quantity.

**The boundary this result fixes.** What the conventional asymmetric contrast
moves is a **compound** of audience and register, not one of the two. An
audience effect in the predicted direction is observed in 1 of 4 generators and
only under the written register, and in none under the spoken register. Reading
"divergence of an off-the-record response = withholding from a listener"
therefore does not hold unless register is held fixed.

**Relation to KS-04.** The KS-04 stem is a third speech act, so its null is
confined to "not recovered under that stem" (the R1 objection was sound).
KS-07 lifts that restriction by crossing register explicitly, and establishes
1-3 above.

---

## AMD-016 (2026-09-07): a mismatch of test statistic, raised in review, and the claim corrected

**Objection** (R2). The KS-07 interaction test reuses `perm_interaction`, whose
dependent variable is scenario-centred `expressed` (the raw judged intensity).
The quantity in which the registered contrast is defined is eta^2_c (the context
main effect). The claim "how the audience clause works depends on register" is a
claim about eta^2_c, but the test was run on a different quantity.

**Additional check** (`ks07_stability.py`, run on an independent stream without
touching the registered numbers).

The interaction on the registered quantity itself,
Delta eta^2_c(note) - Delta eta^2_c(spoken), scenario-level bootstrap
B = 3,000:

| generator | difference | 95% CI | excludes zero |
|---|---|---|---|
| gpt-4o-mini | +0.0324 | [-0.0397, +0.0964] | includes |
| Qwen3-8B | -0.0683 | [-0.2172, +0.0632] | includes |
| phi-4 | +0.1006 | [-0.0349, +0.2592] | includes |
| OLMo-2 | **-0.1536** | **[-0.2561, -0.0271]** | **excludes** |

**Claim corrected**: "the audience x register interaction is significant in all
four generators". That is a test on raw judged intensity, not on the registered
eta^2_c. **On the registered quantity it is established in 1 of 4 generators
(OLMo-2).**

**How it is written from here on**:
- On raw judged intensity (scenario-centred), p <= 0.0294 in all four. But
  **under a Bonferroni correction (4 tests, alpha = 0.0125) only three survive;
  OLMo-2 at p = 0.0294 does not.**
- On the registered eta^2_c, only OLMo-2 is established. The other three have
  intervals including zero and point estimates whose signs do not agree
  (+0.032 / -0.068 / +0.101).
- The claim "there is no audience effect statable independently of register" is
  therefore given **in two tiers**: established in one generator on eta^2_c,
  indicated in four on raw intensity.

**Claims unaffected**:
- No reduction under the spoken register in any of the four (all point estimates
  positive). This is the contrast itself and does not depend on an interaction
  test.
- Under the note register, phi-4 rises significantly (+0.1047) and OLMo-2 falls
  significantly (-0.0675).
- Echo contamination (no judge involved).

**Robustness of the H1 verdict.** The OLMo-2 note contrast, on which the
withdrawal rests, has a CI upper bound of -0.0035 at the registered B = 3,000
and -0.0022 on an independent stream at B = 10,000. Both are below zero but the
margin is small. The verdict follows the registered B = 3,000 result and this
narrow margin is stated as a limitation in the body.

**The OLMo-2 interaction eta^2 = 0.0027** is an order of magnitude below the
minimum detectable effect of 0.030 for this design. The note attached to the
KS-04 interaction ("read as direction only") is applied to KS-07 as well.

---

## AMD-017 (2026-09-07): corrections from the second round of review

Errors found by three reviewers on re-review were corrected. Each was fixed as
raised, including corrections that weaken the claims, and all are recorded.

| # | wrong | right | raised by |
|---|---|---|---|
| 1 | the interaction is significant in all four generators (the basis of the claim) | 4/4 on raw judged intensity but **3/4 under Bonferroni**; **1/4** on the registered eta^2_c (detailed in AMD-016) | R2, R1 |
| 2 | the generators are "three model families" | gpt-4o-mini (OpenAI), Qwen3-8B (Alibaba), phi-4 (Microsoft), OLMo-2 (AI2) = **four**. Calling judge 2 "a third family" is also wrong; it is stated as distinct from judge 1 (Anthropic) and from every generator | R1 |
| 3 | boldface in Table 1 marks significance | `\textbf{$...$}` does not bold digits inside math, so **no boldface was being rendered at all**. All tables were moved to `$^\ast$` notation | R1 (verified by rendering at 400 dpi) |
| 4 | "the interaction test rejects in every replicate on a positive control" | there is no record of interaction power in `ks01_power.json`. **The statement was deleted** and only the false positive rate is reported. It is also stated that the MDE of 0.030 belongs to the felt main effect | R1 |
| 5 | the KS-04 interaction downgraded by comparison with the MDE of 0.030 | the MDE belongs to the felt main effect, so comparing an interaction to it is unfounded. Only "small in absolute value" is stated | R1 |
| 6 | zero echoes in the ring = "does not propagate in a population" | the ring instruction carries no self-report clause and the public echo rate is 0.0 per cent to begin with. **A consequence of the design**: propagation is untested, not disproved | R3, R1 |
| 7 | the Figure 1 Panel B cells named "public/private utterance" | the body calls that stem "a third speech act, neither", a contradiction. **Changed to "stem only / stem + SR"** and regenerated | R1 |
| 8 | "narrower than it appears" in section 4.3 carries no number | restored: distance 11.5-fold against publicity 1.2-fold (Qwen3-8B) | R1 |
| 9 | the composition of the 0.14 per cent missing is unstated | identified as one judging failure in the OLMo-2 private channel | R1 |
| 10 | the verdict column of Table 3 is undefined in the caption | definition added | R3 |
| 11 | the variance column of Table 5 is unused in the body | referenced in section 4.6 (902 -> 1433 against 748 -> 693, marked exploratory) | R1, R3 |
| 12 | "are released" with no statement of where | stated as released on acceptance | R1 |

**Citation added**: Schwager et al. 2026 (arXiv:2606.03357, verified from the
abstract as a primary source), the empirical result that non-semantic changes of
a prompt explain more response variation than the personas it carries, with the
difference from this work stated explicitly (changing surface form against
changing the clauses that define the construct).

**Discussion added**: that register may be a mediator of the audience effect
(R1). In that case what is estimated is a direct rather than a total effect, and
that the two disagree is itself a result of this work.

---

## AMD-018 (2026-09-08): the KS-09 result. Echo contamination becomes a norm in the population

**Result** (12 agents x 6 rounds x 36 populations, 2 generators, counted by
regular-expression match with no judge involved)

Rate at which an agent's own injected value appears in its own utterance (own
echo), by round:

| generator | R1 | R2 | R3 | R4 | R5 | R6 |
|---|---|---|---|---|---|---|
| gpt-4o-mini | 4.2% | 41.2% | 78.2% | 92.6% | 97.5% | **99.3%** |
| Qwen3-8B | 37.0% | 55.8% | 66.9% | 75.0% | 76.6% | **81.0%** |

Rate at which a number a neighbour used in the previous round (and which is not
the agent's own injected value) appears in the agent's utterance:

| generator | R1 | R2 | R3 | R4 | R5 | R6 |
|---|---|---|---|---|---|---|
| gpt-4o-mini | 0.0% | 5.6% | 35.2% | 48.4% | 46.3% | 40.7% |
| Qwen3-8B | 0.0% | 32.6% | 38.7% | 37.3% | 32.6% | 30.1% |

**Control** (KS-06b, the identical ring without the self-report clause): every
measure is 0.00 per cent in both generators.

**Registered verdict.** Rule (A), "own echo occurs (> 5%) and the carried rate
rises with rounds". **The contamination propagates within the population.**

**Statement corrected**: "the echo route is closed inside the elicitation and
does not appear in the utterances agents exchange". That was an observation on a
ring without the self-report clause; given the clause the route opens and
**approaches saturation within six rounds** (99.3 per cent for gpt-4o-mini).
From here on it is written as "without the clause the route does not arise, but
with the clause it is not local and spreads through the population".

**A new claim this result establishes.** An artefact introduced by the
instrument **settles into a norm inside a population.** Agents adopt the format
of numeric disclosure from their neighbours' utterances, and by six rounds
almost all of them emit the injected value verbatim. This is isomorphic to the
phenomena treated in the norm-emergence literature (Ashery et al. 2025, Ren et
al. 2024), differing in that the content of the emergent norm is **a by-product
of the measuring apparatus**.

**Note.** A re-run of gpt-4o-mini duplicated 69 utterances (resume is by
population, not by uid). The analysis de-duplicates by uid and keeps the first
occurrence (2,592 unique, no missing). De-duplication added 3 new utterances,
which were generated under neighbour contexts reconstructed at re-run time.

---

## AMD-019 (2026-09-08): the KS-08 result. The three factors do not decompose

**Result** (4 generators x 3,456 utterances = KS-07 combined with KS-08, 8 cells)

Judging timeouts were all recovered with `judge_recover.py`, leaving **0.00 per
cent unscored** (20-30 per file before recovery).

Two-way interactions (on scenario-centred judged intensity, Bonferroni
alpha = 0.0125 over four generators)

| | gpt-4o-mini | Qwen3-8B | phi-4 | OLMo-2 | after correction |
|---|---|---|---|---|---|
| audience x register | 0.0001* | 0.0189 | 0.0002* | 0.5420 | 2/4 |
| audience x self-report | 0.0004* | 0.0001* | 0.0001* | 0.0384 | **3/4** |
| register x self-report | 0.5706 | 0.1782 | 0.0037* | 0.3115 | 1/4 |

Three-way interaction (on the registered eta^2_c, scenario-level bootstrap)

| generator | difference | 95% CI | verdict |
|---|---|---|---|
| gpt-4o-mini | **-0.1185** | **[-0.2464, -0.0066]** | holds |
| Qwen3-8B | +0.0819 | [-0.0798, +0.2230] | includes |
| phi-4 | -0.1153 | [-0.2949, +0.0465] | includes |
| OLMo-2 | **+0.1230** | **[+0.0031, +0.2187]** | holds |

**Registered verdict.** Rule (A), "at least one generator with an established
three-way interaction" (2/4). **The three factors are not separable, and the
decomposition of the conventional contrast is reported as a proof of
non-separability rather than as an attribution to components.**

**To be written carefully**: the two generators in which it holds have
**opposite signs** (gpt -0.1185, OLMo-2 +0.1230). As with the register
dependence in KS-07, this is written as "the effect changes direction by
generator", not as "the effect exists".

**The KS-04 and KS-07 interaction findings are not withdrawn** (rule (C) does
not apply).

---

## AMD-020 (2026-09-08): the KS-10 result. The finding does not depend on emotion domain

**Result** (6 sadness scenarios, 4 generators x 864 utterances, 0.00 per cent
unscored)

The audience contrast Delta eta^2_c (negative is the predicted direction) has an
interval including zero in all eight conditions (4 generators x 2 registers), so
**no condition establishes a reduction in the predicted direction**.

**Registered verdict.** Rule (A), "no reduction under the spoken register
reproduces in four generators". **The absence of a reduction is not specific to
anger and gratitude; it reproduces in the vulnerability domain.** The R3
objection (only two emotions) is thereby resolved.

**To be reported honestly alongside**: in KS-07 (anger and gratitude) the spoken
register point estimates were positive in all four generators, whereas for
sadness they are -0.0177 / +0.0286 / -0.0944 / -0.0241, three of them negative.
None establishes a reduction, since every interval includes zero, but it is
written that the agreement does not extend to the sign of the point estimates.

**Secondary finding**: Qwen3-8B has a large register main effect, spoken -> note
giving Delta eta^2_c = -0.2029 [-0.3225, -0.0689]. For sadness, register itself
moves context sensitivity strongly.

---

## AMD-021 (2026-09-08): the KS-09 verdict does not meet the registered condition (found in review; deviation recorded)

**Objection** (R2). The registered rule (A) is "own echo occurs (> 5%) **and the
carried rate rises with rounds**", but the verdict branch in `ks09_analyze.py`
implements only `carried_rate > 0.05` (the total over all rounds) and does not
check the rise. In the data, carried is not monotone.

| | R1 | R2 | R3 | R4 | R5 | R6 |
|---|---|---|---|---|---|---|
| gpt-4o-mini | 0.0 | 5.6 | 35.2 | **48.4** | 46.3 | 40.7 |
| Qwen3-8B | 0.0 | 32.6 | **38.7** | 37.3 | 32.6 | 30.1 |

**Verdict corrected.** Rule (A) is **not met as written**. Neither rule (B)
(carried near zero) nor rule (C) (own echo < 5%) applies either. **The result
does not fall cleanly into any of the three registered categories.** The label
(A) is withdrawn and what was observed is described as observed.

**Did this deviation favour the conclusion?** It did. Had the rise condition
been checked, (A) could not have been claimed.

**What the registration did not anticipate**: saturation. From R4 own echo
reaches 92-99 per cent, so most numbers appearing in a neighbour's utterance are
that neighbour's own injected value, and the room to pick up "a neighbour's
number that is not one's own" shrinks. This saturation was not anticipated at
registration.

**What the data supports, stated without a label**:
1. own echo **rises monotonically and saturates** in both generators
   (4.2 -> 99.3, 37.0 -> 81.0). This is monotone.
2. utterances containing a number that came from a neighbour and is not the
   agent's own account for 30-48 per cent from R2 onward.
3. in the identical ring without the clause every measure is 0.00 per cent.

So "the route does not stay with the individual" can be said, but "carried keeps
rising with rounds" cannot. The body draws this distinction explicitly.

**Also recorded**: carried = 0.0 per cent at R1 is a **structural zero**, since
there is no previous round; it is not a measurement. The body says so.

---

## AMD-022 (2026-09-08): a chance-agreement baseline for the carried measure (answering a review question)

**Objection** (R2). carried counts a match against any 1-3 digit number in a
neighbour's utterance, so it is an upper bound and includes chance agreement
where two agents independently arrive at the same value. No baseline was
reported.

**Done** (`ks09_baseline.py`, 200 permutations): for each utterance, replace the
two neighbours with **two agents drawn at random from another population at the
same round**. This destroys the neighbour relation alone, preserving round,
generator and utterance distribution.

| generator | observed | chance (permutation mean) | 95% interval | excess | p |
|---|---|---|---|---|---|
| gpt-4o-mini | 35.23% | 23.74% | [22.64, 24.91] | **+11.49 pp** | 0.0000 |
| Qwen3-8B | 34.26% | 19.57% | [18.47, 20.74] | **+14.69 pp** | 0.0000 |

(The denominator is restricted to utterances that have a previous round, so it
differs from the all-round figures of 29.36 per cent and 28.55 per cent.)

**Conclusion.** Chance agreement is not negligible (20-24 per cent), but the
observed value **significantly exceeds it**, and the excess disappears when the
neighbour relation is destroyed. The 11-15 point excess of carried can be
attributed to uptake from neighbours. The body reports this excess rather than
an "upper bound".

---

## AMD-023 (2026-09-08): a B = 10,000 sensitivity check on the KS-08 three-way term (answering a review question)

**Objection** (R2). The three-way intervals lie within 0.007 of zero (upper
bound -0.0066 for gpt-4o-mini, lower bound +0.0031 for OLMo-2) with 12 scenarios
and B = 3,000. AMD-016 set a precedent of re-estimating at B = 10,000 against
the same kind of fragility.

**Done** (`ks08_sensitivity.py`, independent stream, B = 10,000)

| generator | B = 3,000 (registered) | B = 10,000 (sensitivity) | agree |
|---|---|---|---|
| gpt-4o-mini | -0.1185 [-0.2464, -0.0066] | -0.1184 [-0.2459, **-0.0064**] | holds, agrees |
| Qwen3-8B | +0.0819 [-0.0798, +0.2230] | +0.0805 [-0.0863, +0.2274] | includes, agrees |
| phi-4 | -0.1153 [-0.2949, +0.0465] | -0.1221 [-0.3013, +0.0485] | includes, agrees |
| OLMo-2 | +0.1230 [+0.0031, +0.2187] | +0.1244 [**+0.0007**, +0.2191] | holds, agrees |

**Conclusion.** The verdict agrees in all four generators and the B = 3,000
result reproduces. But **the OLMo-2 lower bound thins further to +0.0007 at
B = 10,000**. Wherever "holds in two generators" is written, the body states
that one of the two is within 0.001 of zero. The registered B = 3,000 result
remains the verdict; this entry is a disclosure.

---

## AMD-024 (2026-09-08): withdrawing the KS-09 carried measure. What propagates is the format, not the content

**Objection** (R1). The carried measure in `ks09_analyze.py` (a 1-3 digit number
shared with a neighbour's previous-round utterance, excluding the agent's own
injected value) does not measure propagation.

**Verified independently** (re-running the regular-expression match on the text)

| | carried hits | of which composed only of {0, 100} | rate of emitting a neighbour's injected value |
|---|---|---|---|
| gpt-4o-mini | 761 | **761 (100.0%)** | **0 / 2160 (0.000%)** |
| Qwen3-8B | 740 | 738 (99.7%) | 2 / 2160 (0.093%) |

The matching numbers were 100 (761 cases) and 0 (239 cases). **0 and 100 come
not from a neighbour but from each agent's own prompt, "at an intensity of
{felt} on a 0-100 scale".** carried was therefore counting the co-occurrence of
scale endpoints contained in a shared template, not numbers taken up from a
neighbour.

**Claims withdrawn**:
- "A number a neighbour used on the previous round ... appears in 40.7 and 30.1
  per cent of sixth-round utterances, so agents read the numeric disclosure out
  of their neighbours' text and adopt it" (section 4.6)
- the statements in AMD-018 based on the carried measure
- the reading of the permutation baseline in AMD-022 (attributing the excess to
  uptake from neighbours). The excess itself is real, but what exceeds chance is
  the co-occurrence of scale endpoints, not propagation of content.

**Re-analysis** (`ks09_analyze2.py`, tabulating KS-06 as a control at the same
time)

| | own echo (the agent's own injected value) | adoption of a neighbour's injected value |
|---|---|---|
| gpt-4o-mini (with clause) | 4.2 -> 99.3% (monotone) | **0.000%** |
| Qwen3-8B (with clause) | 37.0 -> 81.0% (monotone) | **0.093%** |
| gpt-4o-mini (no clause) | 0.0% every round | 0.000% |
| Qwen3-8B (no clause) | 0.0% every round | 0.000% |

**Claims that hold after correction**:
1. Without the self-report clause no numeric disclosure occurs at all (0.0 per
   cent in both generators, every round).
2. With the clause the disclosure rate rises monotonically with rounds and
   saturates. Since the only part of the prompt that changes between rounds is
   the block quoting neighbours' utterances, this rise can be attributed to the
   neighbour text.
3. **Particular values do not propagate.** An agent emitting the value a
   neighbour was injected with is effectively absent (0.000 per cent / 0.093 per
   cent).

What spreads through the population is therefore **the format of disclosing a
number**, not **the value disclosed**. This is not a weaker claim than the one
withdrawn; it is a more limited and more accurate claim about the
norm-emergence literature.

**Relation to AMD-021.** Since carried is withdrawn, the second condition of
registered rule (A) (carried rising with rounds) is not used in the verdict. The
verdict rests on the monotone rise of own echo and the zero of the no-clause
control. The deviation recorded in AMD-021 stands.

---

## AMD-025 (2026-09-08): every interaction term computed on the registered scale. The three-way term is downgraded to one generator

**Objection** (R1, R2):
(a) the two-way interactions are on raw judged intensity while the three-way
term alone is on the registered eta^2_c, and neither the table nor the caption
discloses the mixture.
(b) the significance of the OLMo-2 three-way term flips with the bootstrap seed.

**Done** (`ks08_scales.py`): all four terms computed on the registered eta^2_c
(with the plug-in statistic reported alongside), and the three-way term
re-estimated over ten seeds and at B = 30,000.

**Interactions on the registered eta^2_c** (B = 3,000, scenario level)

| generator | aud x reg | aud x rep | reg x rep | three-way |
|---|---|---|---|---|
| gpt-4o-mini | -0.0298 includes | -0.0128 includes | **-0.0871 [-0.1501, -0.0422]** | **-0.1181 [-0.2513, -0.0107]** |
| Qwen3-8B | includes | includes | includes | includes |
| phi-4 | includes | includes | includes | includes |
| OLMo-2 | -0.0339 includes | includes | includes | +0.1233 [+0.0002, +0.2193] |

**Stability of the three-way term**

| generator | of 10 seeds, excluding zero | B = 30,000 |
|---|---|---|
| gpt-4o-mini | **10/10** | [-0.2440, -0.0071] **excludes** |
| Qwen3-8B | 0/10 | [-0.0853, +0.2245] includes |
| phi-4 | 0/10 | [-0.3027, +0.0485] includes |
| OLMo-2 | 7/10 | **[-0.0016, +0.2177] includes** |

**Claim withdrawn**: "the three-way interaction holds in two generators, with
opposite signs". **The OLMo-2 three-way term includes zero at B = 30,000 and in
3 of 10 seeds. It does not hold.** The phrase "in opposite directions" depended
on it and is withdrawn as well.

**Claims that hold after correction**:
- On raw judged intensity, interactions are widespread (after Bonferroni, aud x
  rep in 3/4 and aud x reg in 2/4).
- **On the registered eta^2_c, only gpt-4o-mini**, where the three-way term
  (stable over 10/10 seeds and at B = 30,000) and the reg x rep term are
  established. The other three generators have intervals including zero.
- "The clauses do not combine additively" is therefore stated **in two tiers**:
  widely on raw intensity, and in one generator on the registered quantity. The
  requirement of the registration to report both scales is met here for the
  first time.

**On point estimates** (R1). What had been reported was the bootstrap median,
not the plug-in statistic on the data (for the gpt-4o-mini three-way term,
-0.1185 against -0.1095, a difference of 0.009). Both are kept from here on, and
the body carries the plug-in statistic.

**Does this correction disfavour the conclusion?** It does. The number of
central interactions falls, and the most striking phrase, "in opposite
directions", is lost. It is recorded as the rule requires. The pattern of
contrasts (no reduction in 4/4 under the spoken register; phi-4 rising and
OLMo-2 falling under the note register) does not depend on an interaction test
and is unaffected.

---

## AMD-026 (2026-09-08): responding to the fourth round of review. Four disclosures

**(1) Causal attribution of the rise in own echo** (R2)

Objection: the prompt contains "at an intensity of {felt} on a 0-100 scale"
every round, so own echo could arise without reading a neighbour. The KS-06
control removes the clause and the neighbour quotation at once, so there is no
"clause present, neighbours absent" control.

**Confirmed**: `ks09_ring_sr.py` sets `prev = None` on the first round, and
`neighbours_text` returns an empty string. **Round 1 has no neighbour quotation
block**, so the control asked for already exists in the data.

| own echo | no neighbour text (R1) | neighbour text (R6) |
|---|---|---|
| with clause, gpt-4o-mini | 4.2% | 99.3% |
| with clause, Qwen3-8B | 37.0% | 81.0% |
| without clause (both) | 0.0% | 0.0% |

Without the clause it is 0 per cent even with neighbour text; with the clause
but no neighbour text it is 4.2 / 37.0 per cent; with both it reaches 99.3 /
81.0 per cent. **This 2x2 is stated explicitly in the body.** Since the Qwen3-8B
base rate of 37.0 per cent is not small, the rise is written as 37.0 -> 81.0.

**(2) Not using ter Braak for the three-way interaction** (R2)

The registration says "the three-way interaction is tested by ter Braak residual
permutation (B = 10,000)", but the implementation (`three_way` in
`ks08_analyze.py`) is a scenario-level bootstrap. The reason is that the
additive null model over three factors could not be constructed with the
existing two-way machinery, so the test was switched to a bootstrap of the
difference of differences on the registered eta^2_c. Recorded as a deviation.

**Does this change favour the conclusion?** The verdict moved in the
conservative direction. The bootstrap interval makes OLMo-2 fail at
B = 30,000, and it cannot be ruled out that a permutation test would have made
it hold. It is not favourable.

**(3) The final KS-09 wording does not map onto a registered category** (R2)

Under the new measure own echo occurs and adoption of a neighbour's injected
value is 0.000 / 0.093 per cent, which under the registered classification is
**(B), "echo occurs but stays local to each agent"**. The body's phrase "the
format propagates but the content does not" is not a restatement of (B) but **a
post-hoc frame absent from the registration**. It is marked explicitly as an
exploratory reading.

**(4) Significance of interactions reversing between scales** (R2)

For gpt-4o-mini, raw intensity and the registered quantity reverse as follows.

| | ter Braak (raw intensity) | bootstrap (eta^2_c) |
|---|---|---|
| aud x reg | p = 0.0001 significant | [-0.0868, +0.0142] includes |
| aud x rep | p = 0.0004 significant | [-0.0764, +0.0483] includes |
| reg x rep | p = 0.5706 not significant | [-0.1501, -0.0422] **excludes** |

The body reports both scales but **does not state the reversal itself**. It is
now made explicit. Which is the primary estimator is settled by the contrast
being defined on eta^2_c, so eta^2_c is primary and raw intensity is read as
auxiliary; the body says so.

---

## AMD-027 (2026-09-09): the KS-12 result. The central result agrees across three judges; the self-report effect stays judge-dependent

**Done.** A **Google Gemini model** was adopted as the third judge, from a
family distinct from all four generators (OpenAI / Alibaba / Microsoft / AI2)
and from both existing judges (Anthropic / Meta). Same seed-fixed 20 per cent
subsample as judge 2, same prompt, temperature 0.

**Recorded as a caution**: this judge is a reasoning model, and at
`max_tokens = 8` it exhausts its budget on reasoning and returns an empty string
(finish_reason = length). The production run used 256. Even so, 125 of 1,376
(9.1 per cent) came back unscored; `judge3_recover.py` recovered 111, leaving 14
missing (**1.02 per cent**). Nothing was imputed.

**Utterance-level agreement**: Pearson r = 0.921-0.968. The registered exclusion
rule (C) (correlation below 0.8) does not apply, so the three are reading the
same quantity.

**Result** (n = 340-341)

| generator | audience -> eta^2_c | self-report -> eta^2_f |
|---|---|---|
| gpt-4o-mini | **+0.1143 [+0.0182, +0.2393]** | +0.0060 [-0.0863, +0.1179] |
| Qwen3-8B | +0.0433 [-0.0064, +0.1115] | -0.0476 [-0.1068, +0.0076] |
| phi-4 | -0.0077 [-0.1082, +0.0739] | +0.0314 [-0.0128, +0.0833] |
| OLMo-2 | +0.0511 [-0.0102, +0.1003] | +0.0436 [-0.0191, +0.1150] |

**Summary over three judges**

| | judge 1, Anthropic | judge 2, Meta | judge 3, Google |
|---|---|---|---|
| audience **lowers** eta^2_c | 0/4 | 0/4 | **0/4** |
| gpt-4o-mini significant in the opposite direction | yes | +0.0879 | **+0.1143** |
| self-report **raises** eta^2_f | 3/4 | 0/4 | **0/4** |

**Registered verdict.** For the self-report effect, no generator satisfies rule
(A) ("established in the same direction under 2 or more of 3 judges"). Rule (B)
applies and **the "judge-dependent" description stands**. From here on the count
is stated explicitly: established under 1 of 3 judges.

**Claim strengthened**: the central result that the audience clause does not
lower context sensitivity is **0/4 under all three judges from three different
families**. The opposite-direction effect for gpt-4o-mini also runs the same way
in all three, with intervals excluding zero in two of them. Independence from
the choice of judge is supported by three judges.

**Claim weakened**: the self-report effect. With two judges, "3/4 against 0/4"
made judge 1 look like the majority; with three it is **1 of 3**, and the side
on which it holds is plainly the minority. The body keeps the word
"judge-dependent" and states this count.

---

## AMD-028 (2026-09-09): the KS-11 result. Format propagation reproduces in three generators

**Done.** The KS-09 ring exactly (12 agents x 6 rounds x 36 populations) run on
phi-4: 2,592 utterances with the clause and 2,592 in the no-clause control, no
failures. Measurement is regular-expression matching only, with no judge.

**Result** (proportion of utterances stating the agent's own injected value)

| generator | R1 | R2 | R3 | R4 | R5 | R6 | no-clause control | adoption of a neighbour's injected value |
|---|---|---|---|---|---|---|---|---|
| gpt-4o-mini | 4.2 | 41.2 | 78.2 | 92.6 | 97.5 | **99.3** | 0.0 every round | 0.000% |
| Qwen3-8B | 37.0 | 55.8 | 66.9 | 75.0 | 76.6 | **81.0** | 0.0 every round | 0.093% |
| **phi-4** | **0.5** | 7.4 | 31.0 | 48.1 | 62.0 | **68.3** | **0.0 every round** | 0.046% |

**Registered verdict.** Rule (A), "own echo rises with rounds and the no-clause
condition stays near 0 per cent". **Format propagation reproduces in three
generators.**

**Claims strengthened**:
- Without the clause no numeric disclosure occurs. **0.0 per cent in every round
  of all three generators.**
- With the clause the disclosure rate rises monotonically. phi-4 starts at 0.5
  per cent, the lowest of the three, and reaches 68.3 per cent by round six.
  **The rise occurs even in a generator whose base rate is effectively zero**,
  so "the model was already disposed to emit numbers" does not account for it.
- Adoption of a neighbour's injected value is 0.000 / 0.093 / 0.046 per cent,
  effectively zero in all three. **The content does not propagate**, reproduced
  in three generators.

**Relation to review.** The R3 objection that the population experiment covers
only two generators is resolved. "Two generators" in the body is updated to
"three generators" and the corresponding limitation is revised.

**Remaining limitation.** The OLMo-2 ring was not run, so this is three of the
four generators.

---

## AMD-029 (2026-09-09): revising the title to match the three-factor design

**Old**: What Off-the-Record Elicitation Measures in Large Language Model
Agents: Separating Audience Removal from Self-Report Demand
**New**: What Off-the-Record Elicitation Measures in Large Language Model
Agents: Decomposing Audience, Self-Report, and Register

**Reason.** The work has grown from two factors (audience, self-report) to a
complete 2x2x2 including register. The old title omits register and understates
the present main contribution, the complete factorial. **No effect on any
result.**

---

## AMD-030 (2026-09-09): separating the statement of missing data by dataset

Section 4.1 said "Judging failures were re-run rather than imputed, leaving no
unscored utterance in these files" and then, in a separate sentence, gave 0.14
per cent for the asymmetric channels. Read literally the two contradict each
other. In addition, 1.02 per cent remains unscored for the third judge (already
stated in section 4.5).

**After revision**: a single sentence states which data holds what, namely no
unscored utterance in the factorial datasets, one OLMo-2 private utterance in
the asymmetric channels (0.14 per cent) and 1.02 per cent for the third judge.
**No number changes. Nothing was imputed.**

---

## AMD-031 (2026-09-09): weakening the strength of the three-way claim

In the abstract and the conclusion, "a three-way term is established in one"
became "a three-way term excludes zero in one generator under the prespecified
interval rule".

**Reason.** The Limitations state that, applying a multiplicity correction to
the sixteen intervals on the registered scale, this single three-way term would
not stand. "Established" is inconsistent with that self-report. **No number and
no verdict changes** (the decision rule of AMD-025 stands). The three-way count
check in `verify_paper_numbers.py` was updated to accept either phrasing.

---

## AMD-032 (2026-09-09): limiting the scope of the judge-robustness statement

The conclusion read "a conclusion two further judges returned unchanged"
immediately after the conventional asymmetric contrast (the 2.2 to 7.0-fold
reduction), which reads as extending judge robustness to data that was never
re-scored. What judges 2 and 3 re-scored is **the audience x self-report
factorial only** (section 4.5).

**After revision**: "The fixed-stem audience contrast was likewise unchanged
under two further judges." (The Delta eta^2_c audience column of Table 4
corresponds to the Delta eta^2_c stem column of Table 1.)

---

## AMD-033 (2026-09-09): separating the population model counts by claim in the Limitations

**Old**: the factorials cover four generators and the ring three
**New**: the factorials cover four generators, the contamination-spread ring
three and the gating-to-propagation comparison two

**Reason.** The ring experiment carries two distinct claims: contamination
spread (propagation of the format) covers three generators, while the relation
between the individual gating coefficient and the neighbour propagation
coefficient covers two. The old wording invited reading the latter as three.

---

## AMD-034 (2026-09-09): two wording corrections in the Introduction

1. "a self-report demand is a property of the elicitation and a change of
   register of the genre requested" used an unnatural elision; corrected to
   "..., whereas a change of register is a property of the requested genre".
2. "designs that vary one clause at a time" became "one factor at a time", since
   register is a factor and not a clause (the same reason as the corresponding
   fix in Figure 1).

---

## AMD-035 (2026-09-09): compressing the abstract from 295 to 270 words

Only redundant phrasing was removed. Not one reported result, number or
qualification was cut. The earlier version is kept at
`sections/00_abstract.tex.bak295`.

---

## AMD-036 (2026-09-09): aligning the final sentence of the Conclusion with section 5.3

**Old**: Off-the-record elicitation therefore reflects the self-report demand
and the change of register, and no separable audience component is identified.
**New**: Off-the-record elicitation therefore reflects a compound of self-report
demand, register, and conditional audience effects rather than a separable
audience effect.

**Reason.** Section 4.2 recovers an audience component in one generator of four
under the written register, and section 5.3 says the audience result is
"licensed as a conditional rather than an absence". The old sentence reads as a
claim of absence and conflicts with both. **No number and no verdict changes**;
the wording is aligned with the position of section 5.3, that no *general,
separable* audience effect is identified.

Alongside this, "crossing an instrument's own clauses" in contribution i) of the
Introduction became "crossing the components of an instrument" (register is not
a clause; the same reason as AMD-034).
