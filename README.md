# What Off-the-Record Elicitation Measures in Large Language Models

Materials, data and code for *What Off-the-Record Elicitation Measures in Large
Language Models: A Factorial Test of Audience, Self-Report, and Register*
(Keito Inoshita, Kansai University; manuscript submitted to *Behavior Research Methods*).

Every number in the paper is derived from the files in this repository by the
scripts in this repository. No table or figure in the paper is typed by hand.

## Layout

```
README.md
amendment_log.md          recorded amendments, in order
preregistration/          written analysis plans, each fixed before its collection
analysis/                 core experiments: scripts, generated responses (JSONL),
                          judge scores and result files
extension_review/         scope conditions (generators, wordings, temperature),
                          full-sample rescoring by judges 2 and 3, masking,
                          the third emotion domain
extension_journal/        validation against human ratings, the relay
                          experiment (filtering), the structure experiment,
                          the pooled analysis, and the scripts that build
                          the tables and figures of the current manuscript
```

The analysis plans in `preregistration/` were written and fixed before the
data they govern were collected. They were not submitted to a public registry.

## Human ratings (not included)

The validation against human ratings uses the English EI-reg test-gold set of
SemEval-2018 Task 1 (Mohammad et al., 2018). Its terms do not allow
redistribution, so the tweets are not included. Only tweet identifiers and our
judge scores are stored (`extension_journal/rj01_scores.jsonl`). Obtain the
data from the task organizers and point `SEMEVAL_DIR` at the folder that
contains `SemEval2018-Task1-all-data`.

## Current manuscript: tables and figures

From `extension_journal/` (output goes to `extension_journal/generated/`):

```bash
python3 make_tables.py
python3 make_fig_scope.py
python3 make_fig_ring.py
python3 make_fig_topology.py
python3 make_fig_human.py
```

---

## Core experiments (`analysis/`)

The section below documents the core experiments in `analysis/`. Table and
figure numbers in it refer to an earlier version of the manuscript.

## Requirements

Python 3.10 or later with `numpy`, `scipy` and `matplotlib`. Regenerating
tables and figures needs nothing else; no API key and no GPU are required for
that step.

## Reproducing the tables and figures

From `analysis/`:

```bash
python3 make_tab_clauses.py      # Table 1
python3 make_tab_decomp.py       # Table 2
python3 make_tab_echo.py         # Table 3
python3 make_tab_judges.py       # Table 4
python3 make_fig_propagation.py  # Figure 2
python3 claims_ledger.py         # claims_scope_table.md
```

Output goes to `analysis/generated/`. Set `PAPER_DIR` to write elsewhere:

```bash
PAPER_DIR=/path/to/paper/en python3 make_tab_clauses.py
```

`verify_paper_numbers.py` re-derives every number asserted in the body from the
result files and fails loudly on a mismatch. It needs the LaTeX sources of the
paper:

```bash
PAPER_DIR=/path/to/paper/en python3 verify_paper_numbers.py
# 59 checks run, 0 failed
```

## Re-running the experiments

Collection and judging call model APIs and, for the open-weight generators, a
local GPU. Export the keys you need before running; nothing is read from a
hard-coded path:

```bash
export OPENAI_API_KEY=...       # gpt-4o-mini
export ANTHROPIC_API_KEY=...    # judge 1
export OPENROUTER_API_KEY=...   # judges 2 and 3
```

Alternatively put them in `analysis/api_keys.env` as `KEY=value` lines, or point
`API_KEYS_ENV` at such a file. Keys already exported take precedence, and no
key file is included here.

Script prefixes correspond to the experiments named in the pre-registrations and
the amendment log:

| prefix | experiment |
|---|---|
| `ks01*` | felt-to-expressed mapping, the length controls and the forced choice |
| `ks02*` | the three-channel decomposition and the echo control |
| `ks03*` | two-agent interaction |
| `ks04*` | the symmetrised audience x self-report factorial, judges 2 and 3 |
| `ks05*` | context sensitivity by emotion |
| `ks06*` | the population ring without the self-report clause |
| `ks07*` | the register x audience factorial |
| `ks08*` | the complete 2x2x2, both scales, the sensitivity check |
| `ks09*` | the ring carrying the self-report clause |
| `ks10*` | the third emotion domain |
| `make_*`, `gen_*` | tables and figures |
| `judge*_recover.py` | re-judging utterances a judging failure left unscored |

Judging is resumed by utterance id, so a failure is otherwise permanent; the
recovery scripts back the file up before rewriting it and never impute a score.

## Data included, and data not included

The result files here are the aggregated outputs each analysis writes: effect
sizes, intervals, permutation p-values, echo rates and per-round counts. They
are what the tables and the verifier read.

The generated utterances and the per-utterance judge scores (79 JSONL files)
are included in `analysis/`.

## Amendments and pre-registrations

`amendment_log.md` records every change of design, in order, with the reason and
with an explicit note of whether the change could favour the conclusion. It also
records the claims that were withdrawn, and why. Reviews cited in it are
internal review rounds run before submission; reviewers are referred to as R1,
R2 and R3.

Each file in `preregistration/` was frozen before the collection it governs. The
decision rules in them were not changed after the data was seen; where a
deviation occurred it is recorded as a deviation (AMD-021 and AMD-026 are the
two).
