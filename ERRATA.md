# Errata for "A Verifiable Environment for Agents That Design Neural Architectures"

The paper (ICLR 2027 submission 46007) cites this repository for every number.
After the reviews we re-measured the claims and recomputed each number from its
committed record. This file lists everything that turned out wrong,
overstated or unsupported, most serious first. Each entry names how it was
checked, so the correction can be checked too. Written 2026-12-02.

## Withdrawn

1. **"LLM reward models approve 24 to 48% of near-miss designs."** 81 of the
   100 near-miss negatives only removed the `output` marker node or the edge
   into it; every real layer was intact. Every judge false positive in the
   per-example records (claude 58, grok 49) falls on those, none on the 19
   real defects. On negatives that fail in any framework, claude and grok
   each approve 1 of 100. Details and the corrected audit:
   `results/nearmiss/README.md`. The qwen, llama and gpt-5.6-sol-pro
   near-miss rows used the same negatives and are withdrawn with it.

## Wrong as stated

2. **Reward-audit rates use the wrong denominator.** `reward_anchor.mjs`
   builds one positive and one negative per task and divides false positives
   (and false negatives) by all examples. The paper describes the rate as the
   share of broken designs approved, which is twice the printed number: llama
   blatant is 1 of 30 broken designs (3.3%), not 1.7%; grok blatant false
   negatives are 3 of 30 valid designs (10%), not 5%.
3. **"No measurement in this paper now rests on the superseded rubric."**
   False. The abstract's 17 to 76 to 80% training chain, the data-scaling
   curve and the repair-conditioned results are rubric v1 runs transcribed
   from logs (VERIFICATION.md Tier B), the curated 8/12 is rubric v2, and the
   calibration records are all dated 2026-07-22, not re-run at HEAD.
4. **The family-holdout policy trained on 3,262 pairs, not 6,000.** The run
   mints 6,000 and then drops the four held-out families (2,400), holdout
   collisions (338) and most of `fix`. Rebuild:
   `node training/build_sft_dataset.mjs --count=6000 --seed=20260716 --exclude-families=txf,gqa,tower,norm`.
5. **The GRPO stage trained on 10 of the 192 evaluation tasks.** The seed-123
   training split and the seed-999 evaluation split share 10 specs verbatim,
   all in the `fix` family, and `train_grpo.py` did not exclude them (the SFT
   minter did). Measured effect is negligible: the policy passes 1 of the 10
   before GRPO and 1 after; on the other 182 tasks SFT scores 71.4% and GRPO
   82.4% (re-run, `results/reviews_gpu/dumps/`). `train_grpo.py` now excludes
   evaluation specs from training by default.
6. **"67 to 93% after one repair round."** 93% is after up to two repair
   rounds (three turns). One round gives 109/120 = 90.8%
   (`amp-claude-v3.json`, `turnsUsed`).
7. **"Ten of eleven reward models still sit at 0% when re-measured at HEAD."**
   Only llama and the four Grok models have HEAD records. The other six rows
   are July runs with no committed output. The blatant intervals printed for
   qwen and claude ([0,2]) imply n of about 200; the runs were n=60, which
   gives [0,6]. The text calls qwen the strongest blatant judge (99.5%
   agreement), while its table row reads 96.7%, below llama.
8. **The near-miss range is stated three ways** (24 to 48%, 26 to 48%, 23.5 to
   48.4%), and the abstract attributes it to eleven models when five were
   measured. Moot after item 1, listed for completeness.
9. **RL replication increments.** One list (+9.4, +3.1, +4.2, +4.2) disagrees
   with the table it summarizes (85.9 to 89.1 is +3.1, and 79.7 has no record),
   and the HEAD GRPO stage ran on an H100, not the A100 the table header names.

## Overstated

10. **"Strictly unseen tasks."** Held-out means no exact spec match. With the
    numbers masked, 182 of the 192 evaluation specs share a template with the
    training data, and the 192 specs reduce to 11 templates. The gains are
    in-distribution, which the paper's own holdout result shows.
11. **"Provably broken designs" in the blatant tier.** The negatives are each
    task's untouched starting graph. At seed 7, 18 of 30 are an empty
    `input -> output` stub; the rest carry a planted blocker or sit far
    outside a budget.
12. **Insert-norm overruns "three to five times" the action budget.** The
    records show 2.0 to 2.5 times (6/3, 9/4, 12/5, 15/6,
    `lb-claude-grok-gen.json`).
13. **Contamination "no span of five or more words anywhere in the corpus."**
    `contamination.mjs` queries one central window per n-gram length (three,
    at the start, middle and end, with `--windows=all`, which the cited run did
    not use). It shows that no probed window occurs, not that no span does.
14. **The health score "ranks designs in the right order wherever it
    varies."** Three families are quoted (+0.85, +0.74, +0.43); the same
    analysis gives gqa -0.18, cnn +0.18 and norm +0.08, and the quality-head
    analysis reports mean |rho|, which hides two wrong-sign families (ae -0.13,
    tower -0.17) and disagrees on trim (+0.85 against -0.45).
15. **The verifier's own recall.** The paper reported 184/184 on three
    hand-written corruption families and a measured norm-width blind spot.
    Random single edits found more: 750 of 834 broken graphs caught before two
    fixes (input width, cycles), against 834 for meta-device execution
    (`results/fuzz/README.md`). After the fixes, 837 of 837 on a freshly drawn
    seed. Its parameter count is weights only and under-counts every built
    model, by up to 20.9% with grouped-query attention
    (`results/fidelity/README.md`).

## Missing artifacts

16. The claim that 88 of 204 held-out failures are disconnected has no
    per-row record; the re-run with every reply kept is
    `results/reviews_gpu/dumps/diag-sft6-heldout.jsonl` and gives a different
    breakdown (`results/REVIEWS_2026-12.md`).
17. The rubric v1 grounding breakdown (80 width-corrupted plus 8 severed, or
    88 width-corrupted) has no committed file.

## What was re-checked and stands

Amplification records (rubric v2 and v3), the shape-blind overstatement
(+13.3 and +14.3 points), the 1.5B and 7B training numbers at HEAD, the
family-holdout pass rates (46 to 0 of 204, 44 to 243 of 308), train/eval
overlap of the SFT data (0 of 192), generator distinctness, the grounding
table, the Grok blatant runs, frontier calibration and the contamination log
itself all match their records.
