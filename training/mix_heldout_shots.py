#!/usr/bin/env python3
"""Append k verified examples per held-out family to the six-family SFT data.

Rebuilds results/followup/data/sft6-plus{25,100}.chat.jsonl (not committed):
  node training/build_sft_dataset.mjs --count=6000 --seed=20260716 \
       --exclude-families=txf,gqa,tower,norm --out=results/followup/data/sft6
  node training/build_sft_dataset.mjs --count=3000 --seed=20261202 \
       --families=txf,gqa,tower,norm --out=results/followup/data/heldfam-pool
  python3 training/mix_heldout_shots.py results/followup/data 25 100
The builder excludes the seed-999 x 512 eval specs from both files.
"""
import collections
import json
import sys

d, ks = sys.argv[1], [int(k) for k in sys.argv[2:]]
raw = [json.loads(l) for l in open(f"{d}/heldfam-pool.raw.jsonl")]
chat = open(f"{d}/heldfam-pool.chat.jsonl").readlines()
assert len(raw) == len(chat)
base = open(f"{d}/sft6.chat.jsonl").read()
for k in ks:
    picked, out = collections.Counter(), []
    for r, c in zip(raw, chat):
        if picked[r["family"]] < k:
            picked[r["family"]] += 1
            out.append(c)
    assert all(v == k for v in picked.values()), picked
    open(f"{d}/sft6-plus{k}.chat.jsonl", "w").write(base + "".join(out))
    print(k, len(out))
