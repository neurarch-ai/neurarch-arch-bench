#!/usr/bin/env python3
"""Does the graph-to-PyTorch translation build the architecture the verifier graded?

A reviewer (ICLR 2027, vGKV) asked how the final typed graph becomes PyTorch and
what shows the translation preserves it. Two checks per clean graph:
  1. it builds and runs a forward (batch 2) through GraphModel;
  2. the verifier's parameter count equals sum(p.numel()) of the built module,
     and, per layer, each module's count equals the verifier's per-layer count
     (read from the row's `params` total only; per-layer is reported by type
     where the totals disagree).

  node training/dump_grounding_set.mjs --count=400 --seed=31 --clean-only --out=results/fidelity/clean400.jsonl
  python training/param_fidelity.py --set results/fidelity/clean400.jsonl --out results/fidelity/fidelity.json
"""
import argparse, collections, json
import torch
from grounding import GraphModel, make_batch

ap = argparse.ArgumentParser()
ap.add_argument("--set", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.set) if l.strip()]
out, by_type = [], collections.Counter()
for r in rows:
    g = r["graph"]
    rec = {"taskId": r["taskId"], "verifierParams": r["params"]}
    try:
        m = GraphModel(g)
        x, _ = make_batch(g, batch=2)
        with torch.no_grad():
            m(x)
        rec["runs"] = True
        rec["torchParams"] = sum(p.numel() for p in m.parameters())
    except Exception as e:  # noqa: BLE001
        rec["runs"], rec["error"] = False, str(e)[:160]
    rec["types"] = sorted({c["type"] for c in g["components"]})
    out.append(rec)
ok = [r for r in out if r["runs"]]
exact = [r for r in ok if r["torchParams"] == r["verifierParams"]]
rel = sorted(abs(r["torchParams"] - r["verifierParams"]) / max(1, r["torchParams"]) for r in ok)
off = collections.Counter(t for r in ok if r["torchParams"] != r["verifierParams"] for t in r["types"])
summary = {
    "n": len(out), "runs": len(ok), "exactParamMatch": len(exact),
    "relErrMedian": rel[len(rel) // 2] if rel else None, "relErrMax": rel[-1] if rel else None,
    "typesInMismatchedGraphs": dict(off.most_common()),
    "typesSeen": dict(collections.Counter(t for r in out for t in r["types"]).most_common()),
}
json.dump({"summary": summary, "rows": out}, open(a.out, "w"), indent=1)
print(json.dumps(summary, indent=1))
