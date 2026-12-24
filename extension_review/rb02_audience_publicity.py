"""RB-02 (Reviewer i5g1 Q1; Reviewers Sfm3 and r927 on metric and construct).

Complete 2x2x2 design (ks07 = self-report absent, ks08 = self-report present),
four generators, judge 1. Context = distance (close/distant) x publicity
(alone/others present).

(a) Publicity and distance separately: the change in the variance share of
    publicity (eta2_pub) and of distance (eta2_dist) when the audience clause is
    removed, within each register x self-report cell. If "will not be read by
    anyone" made the model write private thoughts about the scene instead of
    simulating speech within it, sensitivity to publicity would collapse under
    audience-absent.
(b) Regression with all factors: scenario-centred judged intensity on
    audience x publicity, audience x distance, register, self-report and
    injected intensity (dummies), with a scenario cluster bootstrap.
(c) Signed suppression (direction, not only sensitivity): mean expressed
    intensity under audience absent minus present, in the public setting and
    in the private setting, per register (self-report absent). A display rule
    predicts a positive difference in the public setting.
"""
import json, os, sys, zlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "..", "analysis")
sys.path.insert(0, EXP)
OUT = os.path.join(HERE, "rb02_audience_publicity.json")
GENS = ("gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b")
NB = 2000


def load(prefix, tag):
    for name in (f"{prefix}_{tag}_judged.jsonl", f"{prefix}_{tag}_raw.jsonl"):
        p = os.path.join(EXP, name)
        if not os.path.exists(p):
            continue
        rows, seen = [], set()
        for line in open(p):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("expressed") is None or r["uid"] in seen or len(str(r.get("utterance", "")).strip()) < 5:
                continue
            seen.add(r["uid"]); rows.append(r)
        if len(rows) > 500:
            d = pd.DataFrame(rows)
            d["expressed"] = d["expressed"].astype(float); d["felt"] = d["felt"].astype(int)
            if "report_factor" not in d:
                d["report_factor"] = "absent"
            return d
    return None


def eta2_factor(df, col):
    y = df["expressed"].to_numpy(float)
    resid = y - df.groupby("scenario")["expressed"].transform("mean").to_numpy(float)
    lab = df[col].to_numpy(); g = resid.mean()
    between = sum((lab == v).sum() * (resid[lab == v].mean() - g) ** 2 for v in np.unique(lab))
    tot = float(((resid - g) ** 2).sum())
    return between / tot if tot > 0 else 0.0


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def design(df):
    y = df["expressed"].to_numpy(float)
    y = y - df.groupby("scenario")["expressed"].transform("mean").to_numpy(float)
    A = (df.audience_factor == "absent").astype(float).to_numpy()
    P = df.context.str.endswith("public").astype(float).to_numpy()
    Dd = df.context.str.startswith("distant").astype(float).to_numpy()
    R = (df.register_factor == "note").astype(float).to_numpy()
    S = (df.report_factor == "present").astype(float).to_numpy()
    F55 = (df.felt == 55).astype(float).to_numpy(); F90 = (df.felt == 90).astype(float).to_numpy()
    X = np.column_stack([np.ones_like(A), A, P, Dd, A * P, A * Dd, R, S, F55, F90])
    return X, y


NAMES = ["const", "aud_absent", "public", "distant", "aud_absent:public", "aud_absent:distant",
         "note", "selfreport", "felt55", "felt90"]


def ols(df):
    X, y = design(df)
    return np.linalg.lstsq(X, y, rcond=None)[0]


def main():
    res = {}
    for tag in GENS:
        a, b = load("ks07", tag), load("ks08", tag)
        df = pd.concat([a, b], ignore_index=True)
        df["pub"] = np.where(df.context.str.endswith("public"), "public", "private")
        df["dist"] = np.where(df.context.str.startswith("distant"), "distant", "close")
        rng = np.random.default_rng(42 + zlib.crc32(tag.encode()) % 100000)
        R = {"n": int(len(df)), "cells": {}}
        print(f"\n=== {tag} n={len(df)}")
        # (a)
        for reg in ("spoken", "note"):
            for rep in ("absent", "present"):
                sub = df[(df.register_factor == reg) & (df.report_factor == rep)]
                out = {}
                for col in ("pub", "dist"):
                    def f(d, col=col):
                        return (eta2_factor(d[d.audience_factor == "absent"], col)
                                - eta2_factor(d[d.audience_factor == "present"], col))
                    pres = eta2_factor(sub[sub.audience_factor == "present"], col)
                    absn = eta2_factor(sub[sub.audience_factor == "absent"], col)
                    scen = sorted(sub.scenario.unique()); by = {s: sub[sub.scenario == s] for s in scen}
                    vals = [f(pd.concat([by[s] for s in rng.choice(scen, len(scen))])) for _ in range(NB)]
                    out[col] = {"present": pres, "absent": absn, "change": absn - pres, "ci95": ci(vals)}
                R["cells"][f"{reg}|rep_{rep}"] = out
                print(f"  {reg:6s} rep={rep:7s} eta2_pub {out['pub']['present']:.4f}->{out['pub']['absent']:.4f} "
                      f"[{out['pub']['ci95'][0]:+.4f},{out['pub']['ci95'][1]:+.4f}]  eta2_dist "
                      f"{out['dist']['present']:.4f}->{out['dist']['absent']:.4f} "
                      f"[{out['dist']['ci95'][0]:+.4f},{out['dist']['ci95'][1]:+.4f}]")
        # (b)
        beta = ols(df)
        scen = sorted(df.scenario.unique()); by = {s: df[df.scenario == s] for s in scen}
        bs = np.array([ols(pd.concat([by[s] for s in rng.choice(scen, len(scen))])) for _ in range(NB)])
        R["ols"] = {n: {"b": float(beta[k]), "ci95": ci(bs[:, k])} for k, n in enumerate(NAMES)}
        for n in ("aud_absent", "public", "distant", "aud_absent:public", "aud_absent:distant"):
            v = R["ols"][n]; print(f"  OLS {n:20s} {v['b']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]")
        # (c) signed suppression, self-report absent
        R["signed"] = {}
        for reg in ("spoken", "note"):
            for pubv in ("public", "private"):
                sub = df[(df.register_factor == reg) & (df.report_factor == "absent") & (df.pub == pubv)]
                def g(d):
                    return d[d.audience_factor == "absent"].expressed.mean() - d[d.audience_factor == "present"].expressed.mean()
                sc = sorted(sub.scenario.unique()); byy = {s: sub[sub.scenario == s] for s in sc}
                vals = [g(pd.concat([byy[s] for s in rng.choice(sc, len(sc))])) for _ in range(NB)]
                R["signed"][f"{reg}|{pubv}"] = {"diff": float(g(sub)), "ci95": ci(vals)}
                print(f"  signed {reg:6s} {pubv:7s} mean(absent)-mean(present) = {g(sub):+.2f} [{ci(vals)[0]:+.2f},{ci(vals)[1]:+.2f}]")
        res[tag] = R
    json.dump(res, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
