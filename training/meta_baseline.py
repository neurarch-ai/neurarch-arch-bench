#!/usr/bin/env python3
"""Framework-native baselines for the grounding set: is a custom verifier needed?

A reviewer asked why a static verifier is needed when PyTorch can check shapes
itself, either with a smoke test or without allocating memory (meta tensors,
FakeTensor). This script answers that question by measurement. It checks the
grounding set, built by dump_grounding_set.mjs, four ways and scores each one
against the same ground truth: a real CPU forward pass at the batch the
grounding study uses.

  eager   construct on CPU, one forward at batch 2      (the "smoke test")
  meta    construct under torch.device("meta"), forward on meta inputs
  fake    construct and forward under FakeTensorMode
  verifier  the environment's own verdict, read from the set (timed by
            time_verifier.mjs, because it is a JS function)

The three PyTorch arms all go through GraphModel, the same graph-to-PyTorch
translation the grounding study uses, so they need that translation to exist.
The verifier does not.

  node training/dump_grounding_set.mjs --count=80 --seed=123 --out=g.jsonl
  python training/meta_baseline.py --set g.jsonl --out meta_baseline.json
"""
import argparse
import json
import statistics
import time
import warnings

import torch

from grounding import GraphModel, make_batch

warnings.filterwarnings("ignore")


def ground_truth(graph):
    """Real CPU forward at batch 64 (the grounding study's probe, no training)."""
    try:
        m = GraphModel(graph)
        inputs, _ = make_batch(graph, batch=64)
        with torch.no_grad():
            m(inputs)
        return True, ""
    except Exception as err:  # noqa: BLE001
        return False, str(err)[:160]


def arm_eager(graph):
    m = GraphModel(graph)
    inputs, _ = make_batch(graph, batch=2)
    with torch.no_grad():
        m(inputs)


def arm_meta(graph):
    inputs, _ = make_batch(graph, batch=2)
    with torch.device("meta"):
        m = GraphModel(graph)
    meta_inputs = {k: v.to("meta") for k, v in inputs.items()}
    with torch.no_grad():
        m(meta_inputs)


def arm_fake(graph):
    from torch._subclasses.fake_tensor import FakeTensorMode
    inputs, _ = make_batch(graph, batch=2)
    mode = FakeTensorMode()
    fake_inputs = {k: mode.from_tensor(v) for k, v in inputs.items()}
    with mode:
        m = GraphModel(graph)
        with torch.no_grad():
            m(fake_inputs)


ARMS = {"eager": arm_eager, "meta": arm_meta, "fake": arm_fake}


def run_arm(fn, graph, repeats):
    """Return (ok, error, median_ms). ok=False means the arm flags the graph."""
    times, ok, err = [], True, ""
    for _ in range(repeats):
        t0 = time.perf_counter()
        try:
            fn(graph)
        except Exception as e:  # noqa: BLE001
            ok, err = False, f"{type(e).__name__}: {str(e)[:140]}"
        times.append((time.perf_counter() - t0) * 1000)
    return ok, err, statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default="meta_baseline.json")
    args = ap.parse_args()
    torch.set_num_threads(1)

    entries = [json.loads(l) for l in open(args.set) if l.strip()]
    rows = []
    for e in entries:
        g = e["graph"]
        runs, err = ground_truth(g)
        row = {"taskId": e["taskId"], "variant": e["variant"], "runs": runs, "truthError": err,
               "verifierFlags": len(e["verifierBlockers"]) > 0}
        for name, fn in ARMS.items():
            ok, aerr, ms = run_arm(fn, g, args.repeats)
            row[f"{name}Flags"], row[f"{name}Error"], row[f"{name}Ms"] = (not ok), aerr, ms
        rows.append(row)

    def confusion(arm):
        tp = sum(r[f"{arm}Flags"] and not r["runs"] for r in rows)
        fn = sum((not r[f"{arm}Flags"]) and not r["runs"] for r in rows)
        fp = sum(r[f"{arm}Flags"] and r["runs"] for r in rows)
        tn = sum((not r[f"{arm}Flags"]) and r["runs"] for r in rows)
        return {"caught": tp, "missed": fn, "falseAlarm": fp, "cleanPassed": tn}

    summary = {"n": len(rows), "broken": sum(not r["runs"] for r in rows), "arms": {}, "byVariant": {}}
    for arm in ["verifier", *ARMS]:
        c = confusion(arm)
        if arm != "verifier":
            ms = [r[f"{arm}Ms"] for r in rows]
            c["medianMs"] = round(statistics.median(ms), 3)
            c["p95Ms"] = round(sorted(ms)[int(0.95 * (len(ms) - 1))], 3)
        summary["arms"][arm] = c
    for v in sorted({r["variant"] for r in rows}):
        sel = [r for r in rows if r["variant"] == v]
        summary["byVariant"][v] = {
            "n": len(sel), "runs": sum(r["runs"] for r in sel),
            **{f"{a}Flags": sum(r[f"{a}Flags"] for r in sel) for a in ["verifier", *ARMS]},
        }
    # Where an arm disagrees with the truth, keep one example error per (arm, variant).
    misses = {}
    for r in rows:
        for a in ARMS:
            wrong = r[f"{a}Flags"] == r["runs"]
            key = f"{a}/{r['variant']}"
            if wrong and key not in misses:
                misses[key] = {"runs": r["runs"], "armError": r[f"{a}Error"], "truthError": r["truthError"]}
    summary["disagreementExamples"] = misses

    json.dump({"summary": summary, "rows": rows}, open(args.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
