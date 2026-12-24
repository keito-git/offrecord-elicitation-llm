#!/bin/bash
cd "$(dirname "$0")"
for f in ks02a_*_bare_raw.jsonl; do
  case "$f" in ks02a_gpt-4o-mini*) continue;; esac
  tag="${f#ks02a_}"; tag="${tag%_raw.jsonl}"
  [ -f "ks02a_${tag}_judged.jsonl" ] && continue
  echo "=== judging $tag ==="
  python3 -u ks01c_judge_local.py --tag "$tag" --prefix ks02a
done
