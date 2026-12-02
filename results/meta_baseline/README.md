# Framework-native baselines: meta tensors and FakeTensor vs the verifier

An ICLR 2027 reviewer (ZyGk) asked why a custom static verifier is needed when
PyTorch can check shapes itself. This directory answers by measurement.

## Setup

- Set: `node training/dump_grounding_set.mjs --count=80 --seed=123`, 312 graphs
  (80 clean, 232 corrupted across 7 families).
- Ground truth: a real CPU forward at batch 64 through `GraphModel`, the
  grounding study's graph-to-PyTorch translation. 200 of 312 fail.
- Arms: `eager` (construct on CPU, forward at batch 2), `meta`
  (`torch.device("meta")`), `fake` (`FakeTensorMode`), and the verifier's own
  verdict. One thread, 5 repeats (PyTorch) / 50 repeats after warm-up (verifier),
  medians reported. Apple Silicon laptop, torch from the repo venv.
- Reproduce: `python training/meta_baseline.py --set g.jsonl --out meta_baseline.json`
  and `node training/time_verifier.mjs g.jsonl`.

## Result

| Arm | Caught (of 200 broken) | Missed | False alarms (of 112 that run) | Median ms | p95 ms |
|---|---|---|---|---|---|
| Verifier (before the fix) | 192 | 8 | 0 | 0.005 | 0.012 |
| Verifier (norm width read, same commit as this file) | 200 | 0 | 0 | | |
| Meta tensors | 200 | 0 | 0 | 0.88 | 4.3 |
| FakeTensor | 200 | 0 | 0 | 2.0 | 7.4 |
| Eager smoke test | 200 | 0 | 0 | 1.4 | 76 |

The verifier's 8 misses are all of the `norm-dim` family (8 of 8): a norm whose
width does not match its input. All three PyTorch arms catch it. The
`embedding-vocab` (24) and `kernel-oversize` (8) corruptions run in the ground
truth and every arm, verifier included, passes them.

## What this says

1. **On "does this graph forward-pass", the reviewer is right.** Meta tensors
   catch everything the verifier catches plus the norm-width family, with no
   false alarms, at about 1 ms. Recall is not an argument for the verifier.
2. **What the verifier has is cost and independence from code.** It is about
   175x faster than meta tensors at the median and about 360x at p95, and it
   needs no PyTorch translation of the graph. Every PyTorch arm above needs
   `GraphModel` to exist and to be correct; for an LLM emitting a JSON graph,
   or for a reward loop scoring thousands of rollouts per step, that matters.
   At 1 ms per check, meta tensors are also cheap enough for most uses, so this
   is a modest advantage, not a decisive one.
3. **The norm-width miss was a verifier bug, now fixed.** `declaredInWidth` in
   `bench.mjs` did not read a norm's own width. With it, the verifier flags 8 of
   8 `norm-dim` graphs and still passes all 80 clean ones; the reference policy
   still scores 12/12 and calibration 40/40. The product engine had the same
   gap (`shapeInference.ts`) and gets the same rule. After the fix, recall is
   equal on this set, which says the set is too easy to separate the two, not
   that the verifier matches meta execution in general.
4. **None of this covers what the product checks.** Meta/FakeTensor answer
   "does the forward pass type-check". They do not answer whether the weights
   and KV cache fit the card, whether a tensor-parallel split is legal and
   balanced, or whether a serving config matches the reference. The
   product comparison is a separate measurement on serving and layout configs,
   not this one.

Quote it as: on 312 graphs, meta-device execution caught 200 of 200 forward-pass
failures and the verifier 192 of 200 before a fix to norm widths (200 of 200
after), with zero false alarms each; the verifier ran in 0.005 ms median against
0.88 ms. Quote the before number whenever the after number is quoted.
