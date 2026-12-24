"""
Check that no reported number depends on how many generators a script loops over.

A bootstrap that draws from one generator stream across a loop gives different
answers when the loop length changes, so adding a fifth model would silently
move the numbers already reported for the first four. That happened once here,
in ks04_analyze.py, where a single stream was passed into every contrast; the
per-generator effect for gpt-4o-mini moved from +0.0293 to +0.0219 and crossed
the registered threshold purely because two more generators had been added to
the loop. It is a reproducibility defect rather than a statistical one: a
reader rerunning a subset would not obtain the published figures.

This runs each contrast over a two-generator subset and over the full set and
requires the shared entries to be bit-identical.
"""
import sys
import zlib

import numpy as np

import ks04_analyze as A

SUBSET = ("gpt-4o-mini", "qwen3-8b")
FULL = ("gpt-4o-mini", "qwen3-8b", "phi-4", "olmo2-7b")
N = 600


def contrasts(tags):
    out = {}
    for tag in tags:
        df = A.load(tag)
        if df is None:
            continue
        r1 = np.random.default_rng(A.SEED + zlib.crc32(tag.encode()) % 10000)
        r2 = np.random.default_rng(A.SEED + zlib.crc32(tag.encode()) % 10000 + 1)
        out[tag] = (
            A.boot_contrast(df, "audience_factor", "present", "absent", A.K.ctx_eta2, r1, n=N),
            A.boot_contrast(df, "report_factor", "absent", "present", A.felt_eta2, r2, n=N),
        )
    return out


def main():
    a, b = contrasts(SUBSET), contrasts(FULL)
    bad = []
    for tag in SUBSET:
        if tag not in a or tag not in b:
            continue
        for name, x, y in (("audience", a[tag][0], b[tag][0]),
                           ("report", a[tag][1], b[tag][1])):
            same = all(abs(p - q) < 1e-12 for p, q in zip(x, y))
            print(f"  {tag:>13s} {name:>9s} subset {x[0]:+.4f} full {y[0]:+.4f}  "
                  f"{'identical' if same else 'DIFFERS'}")
            if not same:
                bad.append(f"{tag}/{name}")
    print(f"\n{len(bad)} contrast(s) depend on the loop length")
    for x in bad:
        print(f"  FAIL {x}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
