#!/bin/bash
cd "$(dirname "$0")"
for f in ks01e_*_raw.jsonl; do
  case "$f" in ks01e_gpt-4o-mini*) continue;; esac   # judged inline by ks01e_collect.py
  tag="${f#ks01e_}"; tag="${tag%_raw.jsonl}"
  [ -f "ks01e_${tag}_judged.jsonl" ] && continue
  n=$(wc -l < "$f")
  [ "$n" -lt 720 ] && { echo "skip incomplete $f ($n)"; continue; }
  echo "=== judging $tag ==="
  python3 -u ks01c_judge_local.py --tag "$tag" --prefix ks01e
done
