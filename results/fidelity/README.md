# Does the PyTorch translation build what the verifier graded?

An ICLR 2027 reviewer (vGKV) asked how the final typed graph becomes PyTorch,
and what shows the translation preserves the architecture and stays
executable. `training/param_fidelity.py` builds 400 clean generated graphs
(seed 31, all ten families) through `GraphModel`, runs a forward, and compares
the verifier's parameter count with `sum(p.numel())` of the built module.

## How the translation works

`training/grounding.py::GraphModel` instantiates one `nn.Module` per node
(`build_module`: `nn.Linear`, `nn.Conv2d` with same-padding, `nn.Embedding`,
`nn.MultiheadAttention`, a grouped-query attention module, `nn.LayerNorm`,
`nn.BatchNorm1d`, `nn.ReLU`), executes the nodes in topological order, and
concatenates on `concatenate` nodes. Two conventions are its own: a linear fed
a 4-D map global-average-pools it first, and a linear fed a sequence
mean-pools it. Any other layer type becomes `nn.Identity`. A node with two
parents of different shapes is refused rather than repaired.

## Result

| Check | Result |
|---|---|
| Builds and runs a forward | 400 of 400 |
| Verifier params equal PyTorch params exactly | 0 of 400 |
| Relative error, graphs without GQA (340) | median 0.33%, max 3.7% |
| Relative error, graphs with GQA (60) | median 4.1%, max 20.9% |
| Direction | the verifier under-counts in all 400 |
| Budget verdicts that flip under the true count (320 graphs with a budget) | 0 |

The architecture is preserved; the parameter count is not exact. The
verifier's `estimateParams` counts weight matrices only: no biases, no norm
affine parameters, and nothing for `groupedQueryAttention`, whose projections
are then missing entirely. That is the 21% case.

No reference solution changes verdict, because references sit well inside
their budgets. A policy's design that lands within a few percent under a
`maxParams` line, or a GQA design within about 20%, can pass here and exceed
the budget as built. The paper should say the budget check is on a
weights-only count, or the estimator should count biases, norms and GQA. That
second option changes the grader, so every measured pass rate would need
re-running under it; it is left as a documented limitation, not fixed in
place.

```
node training/dump_grounding_set.mjs --count=400 --seed=31 --clean-only --out=results/fidelity/clean400.jsonl
(cd training && python3 param_fidelity.py --set ../results/fidelity/clean400.jsonl --out ../results/fidelity/fidelity.json)
```
