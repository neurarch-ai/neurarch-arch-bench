# Review follow-up, round 2 (2026-12-02)

Three questions the first round (`results/REVIEWS_2026-12.md`) left open, run
with `modal run training/modal_reviews.py --stage followup` after uploading
`data/` to `archbench-runs:/reviews/followup/data`. Base model Qwen2.5-1.5B-Instruct,
LoRA SFT, rubric v3, verifier at the head of `results/meta-baseline`. Every
number below is in `evals/eval-<label>.json`; every reply, its parse and its
grade is in `dumps/<label>.jsonl`. Held-out split: seed 999, count 512, families
txf, gqa, tower, norm (n=204). Seen split: same draw, the six training families
(n=308).

## 1. Does verifier feedback rescue the held-out collapse? No.

Each row is the policy's own failed held-out reply from
`results/reviews_gpu/dumps/diag-*-heldout.jsonl`, handed back once with the
verifier's failure list (or one line saying it failed), in the repair prompt
`train_grpo.py --repair-prompts` reads. Built by
`training/build_heldout_repair.mjs`.

| Policy | Feedback | Repaired | Parse failures |
|---|---|---|---|
| SFT, six families | verifier failure list | 0 / 204 | 166 |
| SFT, six families | "the design did not pass" | 0 / 204 | 114 |
| untrained | verifier failure list | 16 / 159 (10.1%) | 78 |

The SFT policy cannot use feedback on unseen families at all, and the
failure list makes its output worse to parse than the single bit does. The
untrained model, given the same kind of feedback on its own failures, repairs
one in ten. Caveat: the repair prompt is a format the SFT data never showed,
so this measures the trained policy outside its prompt distribution, which is
also what a deployment would do.

**Reading.** Fine-tuning on six families removed a repair ability the base
model had. Verifier feedback at inference does not substitute for having
seen the family.

## 2. How many examples of an unseen family does it take?

Six-family data (3,262 pairs, rebuilt from the errata command) plus k
verified examples per held-out family, drawn at seed 20261202 with the eval
specs excluded (`training/mix_heldout_shots.py` has the commands; the
training files are rebuilt rather than committed). All three retrained under one image, so k=0 is the control.

| k per held-out family | held-out pass | txf | gqa | norm | tower | seen pass |
|---|---|---|---|---|---|---|
| 0 | 0 / 204 (0%) | 0 | 0 | 0 | 0 | 239 / 308 (77.6%) |
| 25 | 23 / 204 (11.3%) | 8 | 1 | 3 | 11 | not run |
| 100 | 72 / 204 (35.3%) | 29 | 16 | 27 | 0 | 169 / 308 (54.9%) |

The k=0 retrain reproduces the paper's 0/204. A hundred examples per family
recover a third of held-out tasks, and **cost 23 points on the seen
families**, almost all on cnn (44 to 3 of 51), grow (39 to 18) and trim
(51 to 41).

**Why cnn collapsed.** The held-out `norm` family is solved with
`add_component` actions that carry `afterName`; every other family uses
`replace_model` with explicit `connections`. After the mix-in, 49 of 51 cnn
replies put `afterName` inside `replace_model` components (k=0: 8 of 51), and
48 of those 49 fail as orphaned or disconnected. At k=0, plain replies pass
40 of 43. The policy blended two action conventions rather than learning
when each applies.

**Reading.** The collapse is not a missing capability that a few examples
unlock cleanly: adding families moves the policy's output format, and the
format move breaks families it had. A paper claim about transfer should be
made on a family split and should report the seen-family cost next to the
held-out gain.

## 3. Data-scaling curve at HEAD (rubric v3)

Replaces the rubric v1 curve the errata flags (item 3). Seed-999 split,
n=192; untrained baseline 29 / 192 (15.1%, `headfix-untrained-1.5b`).

| SFT pairs | pass@1 | parse failures |
|---|---|---|
| 236 (`sft-250`) | 22 / 192 (11.5%) | 85 |
| 474 (`sft-500`) | 22 / 192 (11.5%) | 72 |
| 945 (`sft-1k`) | 44 / 192 (22.9%) | 42 |
| 2,824 (`sft-3000`) | 124 / 192 (64.6%) | 14 |

The v1 curve read 12.5 / 15.1 / 26.6 / 76.0%. Under v3 the shape holds (below
baseline until about a thousand pairs, then a steep rise) and the top point is
11 points lower. The 3k point here (124) differs from `headfix-sft-1.5b`
(131) by the training image (transformers 4.51.3 vs 4.48.3) and run.

## 4. Contamination, every window (not completed)

`contamination.mjs --windows=every` now probes every n-word window, which is
what the paper's sentence "no span of five or more words" claims (`all`
probes three). Both attempts were rate limited by the public infini-gram API
on the first spec after the controls passed (logs in this directory), while
the same request from curl succeeded. One hand query found the 5-gram
"hidden linear layers with ReLU" in RedPajama (1 document), so the sentence
is false as written. Say instead that no spec's sampled windows appear and
that specs share stock phrasing.

## Cost

Seven SFT runs on A100-40GB and twelve evaluations on L4/A10G, one launch.
