# What the ICLR 2027 reviews asked, and what we measured

Submission 46007 received three reviews (vGKV, ZyGk, 3CtX). This file collects
every measurement we ran in answer, with the record each number comes from.
Several of them revise what the paper claimed; the full list of corrections is
`ERRATA.md`. Measured 2026-12-01 to 2026-12-02.

## 1. Framework-native checking against the verifier (ZyGk)

| Set | Meta / FakeTensor / eager | Verifier |
|---|---|---|
| 312-graph grounding set, 200 broken | 200 / 200 / 200 | 192 before the norm-width rule, 200 after |
| Random single edits, seed 7, 834 broken (before fixes) | 834 | 750 (84 missed, 14 apparent false alarms) |
| Same, after fixes (850 broken under the corrected ground truth) | 850 | 850 |
| Random single edits, seed 11, drawn after the fixes, 837 broken | 837 | 837, 0 false alarms |

The 84 misses were two verifier bugs (input width treated as unknown: 82;
cycles skipped: 2). The 14 false alarms were a bug in our ground truth
(`GraphModel` compared only the last axis of two merging parents). All three are
fixed, with regression tests that fail on the old code. Median per-graph cost at
seed 11: verifier about 0.005 ms, meta 0.87 ms, FakeTensor 3.1 ms, eager 1.3 ms.
Records: `results/meta_baseline*`, `results/fuzz/`.

**Reading.** On forward legality the static verifier matches framework
execution, and only after fuzzing. Its advantage is cost, not accuracy.

## 2. Graph to PyTorch translation (vGKV)

400 clean graphs (seed 31) build and run 400 of 400. The verifier's parameter
count is weights only and under-counts all 400: median 0.33% (max 3.7%) without
GQA, median 4.1% (max 20.9%) with it. 0 of 320 budget verdicts flip. Record:
`results/fidelity/`.

## 3. Coverage of layer types (ZyGk)

The generator emits 11 types, all of which `GraphModel` executes. The verifier
has width rules for about 35 of the editor's 182 types; any other type makes
the width unknown downstream, so checks after it are silent rather than wrong.
Every result in this repository is on the 11 generated types.

## 4. Reward models on verifier-defined negatives (3CtX)

The near-miss result is withdrawn: 81 of 100 negatives only removed the output
marker, and every judge false positive fell on those. On negatives broken in
any framework, claude-sonnet-4-6 approves 1 of 100 and rejects 10 of 100 valid
designs; grok-4.3 approves 1 of 100 and rejects 12 of 100. Record:
`results/nearmiss/`.

## 5. In-distribution training, re-run (vGKV)

Qwen2.5-1.5B on the seed-999 split (n=192), L4, `dumps/headfix-*`:

| Stage | Paper | Re-run | Re-run, without the 10 specs GRPO also trained on |
|---|---|---|---|
| untrained | 29 | 29 | 29 / 182 |
| SFT | 134 | 131 | 130 / 182 (71.4%) |
| GRPO | 153 | 151 | 150 / 182 (82.4%) |

Regrading the re-run's replies with the pre-fix and post-fix verifier changes
no verdict; the 2 to 3 point gap is generation drift across GPUs.

## 6. Held-out families, diagnosed (vGKV, ZyGk, 3CtX)

SFT on 3,262 pairs from six families, evaluated on txf, gqa, tower and norm
(n=204), `dumps/diag-*`:

| | untrained | SFT, six families |
|---|---|---|
| pass | 45 (all norm: 45 of 51) | 0 |
| parse failures | 59 | 56 |
| parseable replies that are a single `replace_model` | | 148 of 148 |

On norm, which forbids `replace_model`, every trained reply is a rebuild. On
txf, 38 of 48 parseable replies pick a head count that does not divide the
width. Adding the output marker to replies that lack one rescues 0.

## 7. Composition of familiar parts (ZyGk)

`generate-compose.mjs`, split `composition`, 64 tasks per family, n=256. Every
layer type and constraint appears in the six training families; the pairings
do not.

| Policy | ctrim-ae | cgrow-cnn | cband-cnn | cband-ae | total |
|---|---|---|---|---|---|
| Qwen2.5-1.5B untrained | 0 | 0 | 0 | 0 | 0 |
| SFT, six families | 50 | 0 | 1 | 13 | 64 (25.0%) |
| SFT, ten families | 51 | 0 | 5 | 9 | 65 (25.4%) |
| SFT + GRPO, ten families | 47 | 0 | 4 | 11 | 62 (24.2%) |
| Qwen3-1.7B untrained | 17 | 0 | 3 | 2 | 22 (8.6%) |
| Qwen3 SFT, six families | 48 | 0 | 0 | 0 | 48 (18.8%) |
| Qwen3 SFT, ten families | 63 | 2 | 0 | 9 | 74 (28.9%) |

In-place trimming transfers to a new structure. Hitting a parameter band on a
structure it was not learned on does not, for either base model. cgrow-cnn
replies mostly fail to parse (arithmetic such as `102*102*102` inside JSON).

## 8. A newer open-weight model (vGKV)

Qwen3-1.7B, same recipe, `enable_thinking=False`, `qwen3.log`:

| | untrained | SFT, ten families | SFT, six families |
|---|---|---|---|
| seed-999 split (n=192) | 41 (21.4%) | 123 (64.1%) | |
| six seen families (n=308) | 48 (15.6%) | | 241 (78.2%) |
| four held-out families (n=204) | 50 (24.5%; norm 50 of 51) | | 0 |

The collapse reproduces, by a different route on norm: Qwen3 does not rebuild,
it inserts in place and exceeds the action budget (21 of 51) or inserts too few
components (8). On txf, gqa and tower it rebuilds, as Qwen2.5 did.

## 9. Verifier feedback against equal-budget self-correction (3CtX)

`amplify.mjs --feedback=verifier|failed-only|blind`, seed 7, n=120, three turns.

| Feedback | claude-sonnet-4-6 | grok-4.3 |
|---|---|---|
| verifier failure list | 80 -> 111 | 86 -> 113 |
| "did not pass" only | 78 -> 96 | 87 -> 103 |
| none (every turn spent) | 80 -> 83 | 86 -> 88 |

About 58% of the lift with the list comes from the single bit that the design
failed. No arm turned a passing first answer into a failing one. Records:
`results/selfcorrect/`.

## Reproduce

GPU stages: `modal run training/modal_reviews.py --stage composition|diagnose|headfix|qwen3`
(results land on the `archbench-runs` volume under `/reviews/`). Everything
else is a `node` or `python3` command in the README of the directory cited.
