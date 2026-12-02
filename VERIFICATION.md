# VERIFICATION.md — claim-by-claim source map

Every headline number in the paper, mapped to its source. Two tiers, stated
honestly:

- **Tier A — replayable artifact.** The raw run output is committed to this
  repository (or the check is keyless and runs in CI). Anyone can recompute the
  number from the artifact without an API key.
- **Tier B — transcribed run.** The number was transcribed from the console
  output of a logged interactive run (API keys or GPU required). The exact
  reproduction command is given; the numbers are internally cross-locked
  (per-family counts must sum to the reported totals, and Wilson intervals are
  recomputable from the reported fractions). Future runs should set the
  documented output variable so these become Tier A.

| Paper claim | Value | Tier | Source / reproduce |
| --- | --- | --- | --- |
| **WITHDRAWN 2026-12-02.** Near-miss, grok with the served id verified | grok-4.3: FP 49/200 = 24.5% [19,31], FN 13/200 = 6.5%, zero provider errors; blatant 0/60 | withdrawn | 81 of the 100 v1 negatives only remove the `output` marker; every false positive in the per-example records falls on those, none on the 19 real defects. See `results/nearmiss/README.md`. Original source: `results/reward-grok-4.3-nearmiss.{json,log}` (2026-09-02); `XAI_MODEL=grok-4.3 REWARD_OUT=<file> node reward_anchor.mjs --provider=grok --count=100 --seed=11 --near-miss`. Replicates the 26.0% measured under the requested id `grok-4` in July, which the harness could not attribute; the intervals overlap almost entirely. |
| RL stage re-measured at HEAD, rubric v3 (1.5B) | +GRPO 100 steps: 134/192 = 69.8% -> 153/192 = 79.7% [73,85], parse failures 13 -> 11, mean reward 0.96 -> 1.11; curated 4/12 | A | `results/modal/qwen1.5b-v3/eval-grpo.json`, `eval-grpo-curated.json` (2026-09-02, one H100); `modal run training/modal_chain.py --model Qwen/Qwen2.5-1.5B-Instruct --tag qwen1.5b-v3 --stages grpo,grpo_eval --gpu H100`. The 2026-08-20 attempt died at step 50 of 100 (A10G, out of memory), which is why this row carried v1 numbers until now. |
| Family-holdout transfer (the OOD result) | held-out families 46/204 = 22.5% -> 0/204 = 0.0%; seen families 44/308 = 14.3% -> 243/308 = 78.9%; 88 of 204 failures disconnected, 56 parse failures | A | `results/modal/ood/eval-{untrained,sft}-{heldout,seen}.json` (2026-09-01, rubric v3); `modal run training/modal_chain.py::family_holdout`, or `::evaluate --model /runs/ood/sft/checkpoint-final --families <set>` for the two post-SFT evaluations alone |
| Amplification at HEAD, rubric v3 grader | claude 82/120 = 68.3% -> 113/120 = 94.2% (+25.8; 28 fixed at k=2, 3 at k=3); grok-4 88/120 = 73.3% -> 112/120 = 93.3% (+20.0; 20 at k=2, 4 at k=3); zero errors | A | `results/amp-claude-v3-head.json`, `results/amp-grok-v3-head.json` (2026-09-01); `AMPLIFY_OUT=<file> node amplify.mjs --providers=<claude|grok> --generate=120 --seed=7 --turns=3`. xAI now serves the `grok-4` id as grok-4.3. The deepseek arm (60% -> 88% on 2026-08-20) has no saved record and was not re-run: no DeepSeek key and the OpenRouter balance is spent. |
| Contamination against RedPajama (infini-gram) | 0/200 specs with any 5+-word span in the corpus; controls 3/3 at 12-gram (32, 29, 15 docs) | A | `results/contamination-200-seed999.log`; `node contamination.mjs --count=200 --seed=999 --delay=1500` (2026-09-01; the first attempt died at 90/200 on a 403 burst, kept as `.attempt1-403.log` in the session, and the script now backs off six times) |
| Training chain re-measured at HEAD, rubric v3 (1.5B) | untrained 29/192 = 15.1%, +SFT (2,824 pairs) 134/192 = 69.8%; curated 2/12 -> 4/12 | A | `results/modal/qwen1.5b-v3/eval-*.json` (Modal A100, 2026-08-20); `modal run training/modal_chain.py --model Qwen/Qwen2.5-1.5B-Instruct --tag qwen1.5b-v3 --stages base,sft,sft_eval` |
| Training chain, 7B policy, rubric v3 | untrained 9/192 = 4.7% (84 parse failures), +SFT 146/192 = 76.0% (15); curated 2/12 -> 5/12 | A | `results/modal/qwen7b-v3/eval-*.json`; same command with `--model Qwen/Qwen2.5-7B-Instruct --gpu A100-80GB` |
| Family-holdout baselines (untrained 1.5B, rubric v3) | held-out families 46/204 = 22.5%, seen families 44/308 = 14.3% | A | `results/modal/ood/eval-untrained-*.json`; `modal_chain.py::family_holdout` |
| Learned quality head vs health score (200 clean graphs) | where both defined (6 families): head |rho| 0.42 vs score 0.28; over all ten 0.42; score undefined on 4/10; health-score weight -0.07 | A | `results/grounding/clean200-triples-shard*.jsonl` (200 triples, all converged, GPU, 2026-09-01) + `results/grounding/quality_head-clean200.{txt,json}`; `python training/quality_head.py --triples <cat of shards> --graphs results/grounding/clean200.jsonl`. The 2026-08-20 run of this fitted 43 triples because the shards trained on CPU and stalled on convolutional graphs; those numbers (0.46 vs 0.26) are superseded. |
| Reward audit, llama-3.3-70b at HEAD | blatant FP 1/60 = 1.7% (agreement 95.0%); near-miss FP 83/200 = 41.5%, FN 6/200 (**near-miss part withdrawn 2026-12-02**, v1 negatives, see `results/nearmiss/README.md`; blatant part stands) | A | `results/reward-llama-3.3-70b-{blatant-n60,nearmiss-n200}.log`; `OPENROUTER_MODEL=meta-llama/llama-3.3-70b-instruct node reward_anchor.mjs --provider=openrouter --count=30 --seed=7` and `--count=100 --seed=11 --near-miss` (2026-09-01) |
| Amplification, v1 generator | 82.1% -> 100% (96/117 -> 117/117, 3 errors excluded) | A | `amp-full.json` (`rows[]`: recompute from `passAtTurn1` / `passFinal`) |
| Amplification, rubric v2 grader | claude 66.7 -> 92.5%, grok 78.3 -> 95.8%, deepseek 48.3 -> 93.3% (zero exclusions) | A | `amp-claude-v3.json`, `amp-grok-v3.json`, `amp-deepseek-v3.json` (2026-07-21); recompute from `rows[].passAtTurn1` / `passFinal` / `turnsUsed` |
| Shape-blind overstatement | claude +13.3 pts (3.3 crash + 10.0 ill-formed), grok +14.3 pts (all crash) | A | keyless: `node rubric_delta.mjs lb-claude-grok-gen.json`; fidelity check reproduces the published v1 rates to 0.4 pts |
| Determinacy is order-dependent | same graph: forward_ok 100% -> `mat1 and mat2 shapes cannot be multiplied (64x332 and 664x1)` after swapping two edges | A | `amp-claude-tower.json` (`gen-tower-18.finalGraph`) rebuilt through `training/grounding.py` with the two edges into `score_head` reversed |
| Frontier tier calibration | claude 27.8% (eval-useful x3), grok 97.2% (saturated x3) | A | `calib-claude-frontier.json`, `calib-grok-frontier.json`; `node calibrate.mjs --provider=<p> --tier=frontier --per-family=12 --seed=11` |
| Amplification, v1 grader (superseded) | 79.2% -> 100% (95/120 -> 120/120) | B | run 2026-07-16; retained because the v1-to-v2 gap is itself a measurement |
| Amplification, v2, deepseek | 59.3% -> 89.8% (35/59 -> 53/59) | B | same command with `--providers=deepseek` |
| Amplification, v2, grok-4 | 86.2% -> 100% (100/116 -> 116/116; 4 parse-error rows excluded; all 16 fixes at k=2) | A | `amp-grok.json` (2026-07-20) |
| Leaderboard, grok-4 | curated 10/12 avg 71 (2474 tok/solve); generated seed-7 88/120 avg 67 | A | `lb-grok-curated.json`, `lb-grok-gen.json` (2026-07-20; the generated run includes transport errors counted as misses) |
| Repair-round ablation (all fixes at k=2) | Table in paper | A (v1) / B (v2) | v1: `amp-full.json` `turnsUsed`; v2: transcribed |
| Per-family pass rates (claude, rubric v2) | 5 families 100%, cnn 91.7%, gqa 66.7%, txf 8.3%, norm 0%, tower 0%; overall 80/120 = 66.7% single-shot and 111/120 = 92.5% with feedback | A | keyless, recompute per family from `amp-claude-v3.json` `rows[].taskId` + `passAtTurn1`/`passFinal`. (The superseded v1 row read 7 families 100%, conv 83%, overall 95/120 = 79.2%.) |
| Training chain, corrected protocol | 17.2% -> 76.0% (SFT) -> 80.2% (+GRPO), n=192 | B | Colab T4 runs 2026-07-16/17; commands in the paper's Reproducibility block; an independent GRPO rerun reproduced 154/192 exactly |
| SFT replications | 77.1% (n=192), 68.8% (n=64), 85.9% (v1 protocol) | B | logged runs, same commands with fresh sessions |
| Repair-conditioned RL (edit families) | repair pass@1 3% (SFT-only) -> 52.6% (80/152, +repair-SFT) -> 69.1% (105/152, +GRPO 100 steps, parse->0); held-out plain skill 78% unchanged | B | Colab T4 2026-07-22; `training/mint_repair_prompts.mjs --families=fix,trim,norm,grow` then `train_grpo.py --repair-prompts`; repair split shares training distribution (same-seed), demonstrates teachability not OOD transfer |
| SFT data-scaling curve (v2) | 12.5% / 15.1% / 26.6% / 76.0% at 236/474/945/3010 pairs (baseline 17.2%); parse fails 97/58/56/14 | B | datasets committed (`training/sft-{250,500,1k}.chat.jsonl`, holdout-excluded); Colab T4 runs 2026-07-17: `python training/train_sft.py --data training/sft-<size>.chat.jsonl --out out/sft-<size> --epochs 2` then `python training/train_grpo.py --eval-only --seed 999 --count 192 --model out/sft-<size>/checkpoint-final` |
| Train/eval overlap | 0 of 192 eval tasks in 3,010 training rows | A | keyless: `node --input-type=module -e "import {generateCases} from './generate.mjs'; import fs from 'fs'; const ev=new Set(generateCases(192,999).map(c=>c.task.spec)); const rows=fs.readFileSync('training/sft-3k.chat.jsonl','utf8').trim().split('\n').map(JSON.parse); let o=0; for (const r of rows){const u=r.messages.find(m=>m.role==='user').content; for (const s of ev) if (u.includes(s)){o++;break;}} console.log({overlap:o})"` |
| Generator v2 distinctness | 17,462 distinct tasks in a 20k draw (seed 999) | A | keyless: `node --input-type=module -e "import {generateCases} from './generate.mjs'; console.log(new Set(generateCases(20000,999).map(c=>c.task.spec)).size)"` |
| Reward audit, blatant tier (8 models) | 0% FP across all; agreement 86.7-98.3% | B | `node reward_anchor.mjs --provider=<p>` per provider (v2, n=60); the tool now prints the resolved model id |
| Reward audit, Grok models (served ids verified) | grok-4.6 57/60 = 95.0%, grok-4.5 57/60 = 95.0%, grok-4.20-0309-reasoning 56/60 = 93.3%, grok-4.3 56/60 = 93.3%; 0% false-positive on all four; all four miss the same three examples (4, 24, 44 of the seed-7 set) and the two that miss a fourth miss a different one | A | `results/reward-grok-{4.6,4.5,4.20-0309-reasoning,4.3}-blatant.{json,log}` (2026-09-02); `XAI_MODEL=<id> REWARD_OUT=<file> node reward_anchor.mjs --provider=grok --count=30 --seed=7`. Supersedes the three 2026-07-17 `.txt` runs, which are byte-identical, record no model id, and were labelled `grok-4.5` / `grok-4.20` / `grok-4-fast` by filename alone; xAI answers both `grok-4` and `grok-4-fast` with grok-4.3, so those two rows were one model. |
| **WITHDRAWN 2026-12-02.** Near-miss collapse (n=200) | qwen 48.4% [41,56], claude 30.5% [25,37], grok 26.0% [20,32] FP | withdrawn | 81 of the 100 v1 negatives only remove the `output` marker; every false positive in the per-example records falls on those, none on the 19 real defects. See `results/nearmiss/README.md`. Original source: run 2026-07-22; `node reward_anchor.mjs --provider=<p> --count=100 --seed=11 --near-miss`; qwen n=182 after 18 provider errors. Replicates the earlier n=60 run (46.7/33.3/25.5) with ordering unchanged |
| Grounding study (rubric v2) | 184/184 corrupted blocked and 0/184 complete a forward pass; 80/80 clean construct and run, 90% train | A | `grounding_results.csv` (2026-07-21, torch 2.8, seed 123). Keyless, no GPU: `node training/dump_grounding_set.mjs --count=80 --seed=123 --out=g.jsonl` then `python training/grounding.py --set g.jsonl --steps 60` |
| Grounding study (rubric v1, superseded) | 96/96 blocked fail forward; 88 width-corrupted graphs passed the rubric and crashed; Spearman -0.581 | B | `training/README.md` run table (2026-07-04, seeds 123+777). Retained because the v1-to-v2 delta measures what a shape-blind rubric misses |
| Score vs achievable quality | cross-family rho -0.02 (n=80, 800 steps to convergence); undefined within 4 families (identical scores); +0.85/+0.74/+0.43 where it varies; rho(score, params) -0.56 | A | `triples.jsonl` (2026-07-22); `python training/grounding_at_scale.py --set g.jsonl` then `python training/analyze_grounding.py --triples triples.jsonl`, keyless |
| Curated split | claude 8/12 at mean 81 (`lb-claude-grok-curated.json`); two independent reruns of the same split read 7/12 at mean 70 (`lb-claude-curated-v2.json`) and 7/12 at mean 76 (public leaderboard). Read it as a 7-8 of 12 measurement; all three predate the vacuity fix and include one free point | A | `leaderboard-data.json` on the public leaderboard (transcribed from the harness run of 2026-07-08; failure categories are per-reason, a task can trigger more than one) |
| Reasoning traces (claude) | mint yield 327/451 = 72.5% (49 API errors excluded); 306 survive rubric v2 and are the released set | A | `arch-reasoning-claude.stats.json` + `arch-reasoning-claude.card.md`; dataset public on Hugging Face |
| Reasoning traces (grok-4) | two mint runs, 439/500 = 87.8% and 437/500 = 87.4% (zero API errors in both); released set = 392-row union, every row re-graded under rubric v2 at merge | A | `arch-reasoning-grok.stats.json` + `arch-reasoning-grok.card.md`; merge via `training/combine_traces.mjs` (2026-07-21) |
| Verifier-as-tool (grok-4) | generated: raw 24/28 = 85.7% -> tool 29/29 = 100% (+14.3 pts, 1.17 audits/task); frontier: raw 28/29 = 96.6% -> tool 30/30 = 100% | A | `tooluse-grok.json`, `tooluse-grok-frontier.json` (2026-07-17); `node tool_use.mjs --provider=grok --generate=30 --seed=7 [--tier=frontier]`; one provider 429 excluded from both arms |
| Harness self-tests | reference 100%, noop 0% | A | keyless, in CI: `node calibrate.mjs --policy=reference` / `--policy=noop` |
| Satisfiability + non-vacuity | 500/500 references pass; edit-in-place starts fail untouched | A | `npx vitest run` (`generate.test.ts`) |
| Wilson 95% intervals | all bracketed values | A | recompute: `python3 -c "import math; k,n=95,120; z=1.959964; p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)); print(round(100*(c-h)/d), round(100*(c+h)/d))"` |

Notes:

- **Rubric versioning.** Every number above was measured under rubric v1
  except the grounding study and the oracle row, which were re-measured under
  v2 on 2026-07-21 (both are keyless, so they were the two that could be
  re-run immediately).
  Rubric v2 (commit `f3f3bff`) later implemented Algorithm 1's linear-width
  and orphan checks, closing the grounding study's documented blind spot.
  Tier A replays that recompute from stored rows (e.g. `amp-full.json`) are
  unaffected; live re-runs at HEAD grade stricter, so convolutional-head
  tasks score lower than the v1 numbers. To reproduce v1 grading exactly:
  `git checkout f8e95fd -- bench.mjs`. `bench.mjs` exports `RUBRIC_VERSION`.
- Tier B exists because early runs did not set `AMPLIFY_OUT` (amplify) or `tee`
  (reward audits, training evals). The numbers were transcribed at run time and
  are consistent under the cross-locks above, but the raw JSON for those
  specific runs was not retained. Every command above writes an artifact when
  re-run as shown.
- The v1 amplification artifact (`amp-full.json`) is committed precisely so the
  replication claim ("v1 82 -> 100 replicates on v2 within three points") has a
  replayable side.
