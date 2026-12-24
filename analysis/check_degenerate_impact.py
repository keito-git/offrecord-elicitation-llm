"""Check whether the three sub-five-character OLMo-2 utterances change anything.

The paper states that degenerate utterances are excluded. That filter is
implemented in the factorial analysis only, where no generator produced any.
In the asymmetric channels OLMo-2 produced three. This script reports the
context and private-state main effects with and without them, so that the
paper can state the actual treatment rather than an assumed one.
"""
import json
import numpy as np

import ks01_analyze as A
import ks01_grid_analyze as G

FILES = {
    "public": "ks01c_olmo2-7b_judged.jsonl",
    "private": "ks01c_olmo2-7b_private_judged.jsonl",
}
B_PERM = 10000
SEED = 42

for ch, path in FILES.items():
    df = G.load(path)
    keep = df["utterance"].map(lambda u: len(str(u).strip()) >= 5)
    with_all = A.analyse(df, B_PERM, np.random.default_rng(SEED), f"{ch}/all")
    without = A.analyse(df[keep], B_PERM, np.random.default_rng(SEED), f"{ch}/filtered")
    print(f"{ch:8s} n {len(df)} -> {int(keep.sum())}")
    for field in ("context_main_effect", "felt_main_effect"):
        a = with_all[field]["eta_squared"]
        b = without[field]["eta_squared"]
        print(f"  {field:20s} retained {a:.4f}   removed {b:.4f}   diff {b - a:+.4f}")
