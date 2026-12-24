#!/bin/bash
# Judge every collected open-weight generation file that has no _judged counterpart.
cd "$(dirname "$0")"
for f in ks01c_*_raw.jsonl; do
  tag="${f#ks01c_}"; tag="${tag%_raw.jsonl}"
  [ -f "ks01c_${tag}_judged.jsonl" ] && continue
  echo "=== judging $tag ==="
  python3 -u ks01c_judge_local.py --tag "$tag"
done
