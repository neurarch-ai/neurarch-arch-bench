# The near-miss reward-model result was mostly a representation artifact

**Correction, 2026-12-02.** The paper and earlier versions of this repository
reported that LLM reward models approve 24 to 48% of near-miss designs (one
edit from correct) while approving none of the blatantly broken ones. That
result does not survive the checks below and is withdrawn. What replaces it
is in the second table.

## What the near-miss negatives were

`reward_anchor.mjs --near-miss` (now tier v1) built each negative by one of
three edits, tried in rotation, keeping the first the grader rejects: drop the
last connection, bump `numHeads` off divisibility, or drop the last component.
In the generated graphs the last component is the `output` marker and the last
connection is the edge into it. So at seed 11, 100 tasks:

| Negative as built | Count | Fails a real PyTorch forward through `GraphModel` |
|---|---|---|
| `output` marker removed, or the edge into it removed; every real layer intact | 81 | yes, but only because `GraphModel` requires an `output` node |
| a real defect (broken divisibility, or an inner edge / inner node removed) | 19 | yes |

An `nn.Module` whose last layer is the head and has no separate output marker
is a complete network. A judge that approves it is not plainly wrong; it is
disagreeing with this graph format's convention.

## Who approved what

The judge sees the spec and the serialized graph (`serializeModel`) and
answers PASS or FAIL. Per-example records joined to the table above:

| Judge | Output-marker negatives approved | Real-defect negatives approved |
|---|---|---|
| claude-sonnet-4-6 (re-run 2026-12-02) | 58 of 81 | 0 of 19 |
| grok-4.3 (committed run, 2026-09-02) | 49 of 81 | 0 of 19 |

Every false positive in both records is an output-marker negative.

## Tier v2: negatives that are broken in any framework

`reward_anchor.mjs --near-miss=v2` never touches the output marker. Each
negative is a defect a hand-written module also fails on: a mid-chain linear's
`inFeatures` one off from upstream (76), broken head divisibility (14), a norm
width one off (5), a mid-chain conv's `inChannels` one off (5). All 100 fail a
real forward; all 100 originals run (`nm-v2.scored.json`).

| Judge | Real-defect negatives approved | Valid designs rejected | Provider errors |
|---|---|---|---|
| claude-sonnet-4-6 | 1 of 100 | 10 of 100 | 0 (re-run; the first run lost 9 to the network and read 1 of 95, 10 of 96) |
| grok-4.3 | 1 of 100 | 12 of 100 | 0 |

On near-misses that are broken in any framework, both judges are almost never
fooled. Their error is the other way: rejecting about one valid design in ten.

## Two more corrections to how the old result was stated

- `falsePos` in `reward_anchor.mjs` is divided by all examples, positives
  included (n=200, 100 negatives). The paper described it as the share of
  broken designs approved. A rate of 24.5% over 200 examples is 49% of the 100
  broken designs.
- The rows for qwen-2.5-72b, llama-3.3-70b and gpt-5.6-sol-pro used the same
  v1 negatives and are withdrawn with the rest. They were not re-run: the
  OpenRouter balance that reached them is spent.

## What still stands

The blatant tier, whose negatives are each task's untouched starting graph,
is unaffected by this. The deterministic verifier's own 0%
is a property of its definition, not a finding.

## Files

- `nm.jsonl`, `nm100.jsonl` and `*.scored.json`: the v1 set (200 and 100
  tasks, seed 11) and its real-forward ground truth.
- `nm-v2.jsonl`, `nm-v2.scored.json`: the v2 set and its ground truth.
- `reward-claude-v2-rerun.{json,log}` (complete), `reward-claude-v2.{json,log}`
  (first attempt, 9 network errors), `reward-grok-v2.{json,log}`,
  `reward-claude-v1.{json,log}`: audits with per-example `kind`.

```
node training/nearmiss_execution.mjs --tier=v2 --count=100 --seed=11 --out=results/nearmiss/nm-v2.jsonl
(cd training && python3 meta_baseline.py --set ../results/nearmiss/nm-v2.jsonl --repeats 1 --out ../results/nearmiss/nm-v2.scored.json)
REWARD_OUT=results/nearmiss/reward-claude-v2.json node reward_anchor.mjs --provider=claude --near-miss=v2 --count=100 --seed=11
```
