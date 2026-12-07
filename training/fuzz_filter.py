#!/usr/bin/env python3
"""Drop fuzz rows whose CPU forward does not fit a laptop: any conv2d kernel
over 99 (the largest the grounding set shows running). Prints what it drops.

  python3 training/fuzz_filter.py results/fuzz/fuzz-s11.jsonl   # writes fuzz-s11.run.jsonl
"""
import json
import sys

src = sys.argv[1]
rows = [json.loads(l) for l in open(src) if l.strip()]


def too_big(r):
    return any(c["type"] == "conv2d" and isinstance((c.get("params") or {}).get("kernelSize"), (int, float))
               and c["params"]["kernelSize"] > 99 for c in r["graph"]["components"])


keep = [r for r in rows if not too_big(r)]
with open(src.replace(".jsonl", ".run.jsonl"), "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in keep)
print(f"kept {len(keep)}, dropped {len(rows) - len(keep)}: {[r['detail'] for r in rows if too_big(r)]}")
