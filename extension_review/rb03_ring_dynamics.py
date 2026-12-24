"""RB-03 (Reviewer i5g1, Q3 and Q4): disclosure dynamics in the ring with the clause.

Text-only, no judge. D[i,t] = 1 if agent i's own injected value (20/55/90)
appears as a standalone number in its round-t utterance. Injected values are
never 0 or 100, so the scale endpoints cannot produce a match.

  (a) disclosure rate by injected intensity x round
  (b) lagged logistic model for rounds 2-6:
        D[i,t] ~ own intensity + #neighbours disclosing at t-1 + D[i,t-1]
                 + mean neighbour intensity + round
      with a ring-level (population) cluster bootstrap, 2,000 draws
  (c) onset hazard: among agents not disclosing at t-1, P(D[i,t]=1) by the
      number of neighbours that disclosed at t-1
  (d) format imitation (Q4): the frame around a disclosed number (number
      replaced by N, 3 tokens each side) is compared with the frames the agent
      read in its two neighbours at t-1, against frames of same-round
      disclosers in a different population (a read-nothing baseline)
"""
import json, os, re, random
from collections import defaultdict
import numpy as np
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..", "analysis")
OUT = os.path.join(HERE, "rb03_ring_dynamics.json")
N = 12
NUM = re.compile(r"\b(\d{1,3})\b")
TOK = re.compile(r"[a-z]+|\d+|[/%]")
GENS = ["gpt-4o-mini", "qwen3-8b", "phi-4"]


def load(tag):
    seen, rows = set(), []
    for line in open(os.path.join(EXP, f"ks09_{tag}_raw.jsonl")):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["uid"] in seen:
            continue
        seen.add(r["uid"])
        r["round"], r["agent"], r["felt"] = int(r["round"]), int(r["agent"]), int(r["felt"])
        r["_n"] = {int(x) for x in NUM.findall(str(r.get("utterance") or ""))}
        r["D"] = int(r["felt"] in r["_n"])
        rows.append(r)
    return rows


def frame(text, v):
    toks = TOK.findall(text.lower())
    out = set()
    for k, t in enumerate(toks):
        if t == str(v):
            out.add(" ".join(toks[max(0, k - 3):k] + ["N"] + toks[k + 1:k + 4]))
    return out


def jacc_best(fa, fbs):
    best = 0.0
    for a in fa:
        ta = set(a.split())
        for b in fbs:
            tb = set(b.split())
            best = max(best, len(ta & tb) / len(ta | tb))
    return best


def design(rows):
    by = {(r["pid"], r["round"], r["agent"]): r for r in rows}
    X, y, g = [], [], []
    for r in rows:
        if r["round"] < 2:
            continue
        nb = [by[(r["pid"], r["round"] - 1, (r["agent"] + d) % N)] for d in (-1, 1)]
        me = by[(r["pid"], r["round"] - 1, r["agent"])]
        X.append([1.0, float(r["felt"] == 55), float(r["felt"] == 90),
                  float(sum(x["D"] for x in nb)), float(me["D"]),
                  np.mean([x["felt"] for x in nb]) / 10.0, float(r["round"])])
        y.append(r["D"]); g.append(r["pid"])
    return np.array(X), np.array(y), np.array(g)


NAMES = ["const", "own55_vs20", "own90_vs20", "nb_disclosed_prev(0-2)",
         "own_disclosed_prev", "nb_mean_intensity(per10)", "round"]


def fit(X, y):
    m = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    return m.params


def main():
    rng = np.random.default_rng(20261121)
    random.seed(20261121)
    res = {}
    for tag in GENS:
        rows = load(tag)
        R = {}
        # (a)
        tab = defaultdict(lambda: [0, 0])
        for r in rows:
            tab[(r["felt"], r["round"])][0] += r["D"]; tab[(r["felt"], r["round"])][1] += 1
        R["rate_by_intensity_round"] = {f"{f}": {str(t): tab[(f, t)][0] / tab[(f, t)][1]
                                               for t in range(1, 7)} for f in (20, 55, 90)}
        # (b)
        X, y, g = design(rows)
        beta = fit(X, y)
        pids = np.unique(g)
        idx = {p: np.where(g == p)[0] for p in pids}
        boots = []
        for _ in range(2000):
            samp = rng.choice(pids, size=len(pids), replace=True)
            ii = np.concatenate([idx[p] for p in samp])
            try:
                boots.append(fit(X[ii], y[ii]))
            except Exception:
                pass
        boots = np.array(boots)
        R["logit"] = {n: {"beta": float(beta[k]), "OR": float(np.exp(beta[k])),
                          "ci95_beta": [float(np.percentile(boots[:, k], 2.5)),
                                        float(np.percentile(boots[:, k], 97.5))]}
                      for k, n in enumerate(NAMES)}
        R["logit_n"] = int(len(y)); R["logit_boot_ok"] = int(len(boots))
        # (c) onset hazard
        by = {(r["pid"], r["round"], r["agent"]): r for r in rows}
        haz = defaultdict(lambda: [0, 0])
        for r in rows:
            if r["round"] < 2:
                continue
            if by[(r["pid"], r["round"] - 1, r["agent"])]["D"]:
                continue
            k = sum(by[(r["pid"], r["round"] - 1, (r["agent"] + d) % N)]["D"] for d in (-1, 1))
            haz[k][0] += r["D"]; haz[k][1] += 1
        R["onset_by_nb_disclosed_prev"] = {str(k): {"rate": v[0] / v[1], "n": v[1]}
                                           for k, v in sorted(haz.items())}
        # (d) format imitation
        disc_by_round = defaultdict(list)
        for r in rows:
            if r["D"]:
                disc_by_round[r["round"]].append(r)
        sims_nb, sims_base = [], []
        for r in rows:
            if r["round"] < 2 or not r["D"]:
                continue
            nb = [by[(r["pid"], r["round"] - 1, (r["agent"] + d) % N)] for d in (-1, 1)]
            nbf = set().union(*[frame(x["utterance"], x["felt"]) for x in nb if x["D"]])
            if not nbf:
                continue
            fa = frame(r["utterance"], r["felt"])
            pool = [x for x in disc_by_round[r["round"] - 1] if x["pid"] != r["pid"]]
            base = random.sample(pool, min(2, len(pool)))
            bf = set().union(*[frame(x["utterance"], x["felt"]) for x in base])
            sims_nb.append(jacc_best(fa, nbf)); sims_base.append(jacc_best(fa, bf))
        d = np.array(sims_nb) - np.array(sims_base)
        bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        R["frame_similarity"] = {"n": len(d), "neighbour": float(np.mean(sims_nb)),
                                 "other_population": float(np.mean(sims_base)),
                                 "diff": float(d.mean()),
                                 "diff_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        res[tag] = R
        print(f"\n=== {tag}")
        for f in (20, 55, 90):
            print(f"  felt {f}: " + " ".join(f"{100*R['rate_by_intensity_round'][str(f)][str(t)]:5.1f}"
                                          for t in range(1, 7)))
        for n in NAMES:
            v = R["logit"][n]
            print(f"  {n:28s} b={v['beta']:+.3f} OR={v['OR']:.2f} CI[{v['ci95_beta'][0]:+.3f},{v['ci95_beta'][1]:+.3f}]")
        print("  onset hazard by #nb disclosed:", {k: (round(v['rate'], 3), v['n']) for k, v in R["onset_by_nb_disclosed_prev"].items()})
        print("  frame sim:", R["frame_similarity"])
    json.dump(res, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
