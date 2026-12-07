# neurarch-arch-bench

**A verifiable benchmark for agents that design neural-network architectures.**

A model is shown a spec ("design a CNN for CIFAR-10 under 50M params") and a starting graph. It emits a set of graph edits. We apply them and grade the resulting architecture against programmatic constraints: is it structurally valid, connected, within budget, does it contain the right kinds of layers. No human judge, no LLM judge, no GPU. Deterministic and reproducible.

```
spec + graph  ──▶  model emits edit actions  ──▶  apply  ──▶  verify + grade
```

> **Read this before training on it.** A policy trained here does not transfer to architecture families it has not seen. Qwen2.5-1.5B fine-tuned on six task families: held-out families went from 46/204 = 22.5% untrained to **0/204 = 0.0%** after SFT, while seen families went from 14.3% to 78.9% (rubric v3, measured 2026-09-01; details and raw evaluations in [training/README.md](./training/README.md#family-holdout-transfer-measured-2026-09-01-the-result-is-negative) and [VERIFICATION.md](./VERIFICATION.md)). Use it to measure and to train within the families it covers, and evaluate any claim of generality on a family split, not a seed split.

## Why a benchmark like this

The scarce ingredient in RL and agent evaluation is a **verifier**: a function that, given a candidate, says how good it is, cheaply and without a human. Code and math have one (a compiler, a unit test). Architecture design did not have a public one. This is that verifier, plus a task set, plus a leaderboard runner.

It measures something narrow and real: **can a model turn a natural-language spec into a valid, connected, budget-respecting neural network**, expressed as edits to a structured graph. A model that hallucinates a layer that doesn't wire up, picks an attention head count that doesn't divide the embedding dim, or blows the parameter budget, fails, and the failure is machine-checkable.

This makes the loop **evidence-gated**: a policy cannot turn "I designed it" into "it passed" on its own say-so. The edits are applied, the resulting graph is re-read, and the grade is a fact the verifier computes, never a claim the model asserts. Every score in this repo is a read-back, not a judgment call.

## Run it

Zero dependencies, no build step.

**Try it with no API key.** The `reference` provider replays a known-good solution for every task, so the whole thing runs out of the box and prints the oracle (upper-bound) leaderboard:

```bash
node leaderboard.mjs --providers=reference
```

```
[PASS] reference cnn-cifar              score= 80 params=19936
[PASS] reference text-encoder           score= 63 params=3971584
...
-- Leaderboard --
  reference  12/12 passed  avg score 75
```

**Rank real models.** Bring an API key for whichever you want to measure:

```bash
XAI_API_KEY=xai-...        node leaderboard.mjs --providers=grok
ANTHROPIC_API_KEY=sk-...   node leaderboard.mjs --providers=claude
GEMINI_API_KEY=AIza...     node leaderboard.mjs --providers=gemini

# rank several at once, subset of tasks, markdown output for pasting
node leaderboard.mjs --providers=grok,claude,gemini --only=cnn-cifar,text-encoder --format=md

# pin a specific model, dump JSON
XAI_MODEL=grok-3 LEADERBOARD_OUT=board.json node leaderboard.mjs --providers=grok
```

A failing row shows exactly why:

```
[FAIL] grok     text-encoder           score= 18 params=0
         - structural blocker: attn: embedDim 100 not divisible by numHeads 7
```

See [RESULTS.md](./RESULTS.md) for the oracle baseline and how to contribute model rows.

Robustness and difficulty are documented as evidence, not claims:
[ROBUSTNESS.md](./ROBUSTNESS.md) is the red-team report (every gaming
strategy, its defense, the pinned test, and the open residual risks), and
`calibrate.mjs` measures per-family pass rates against the 2-3% hard-band
floor labs cite, with keyless self-tests that bracket the harness itself.
Working with the environment at a lab? See [LABS.md](./LABS.md).

## Submit your run to the public ledger

Scores in your terminal are yours; scores on the public board are ours to
defend, so the ledger accepts **action plans, never numbers**. The server
re-applies your plans and grades them with the same verifier this repo ships,
then stores its own verdict at a permanent URL you can cite in a paper or a
README. No account, no API key.

```bash
# 1. run with traces on (records the plans your policy emitted)
XAI_API_KEY=... node leaderboard.mjs --providers=grok --traces=traces.jsonl

# 2. submit the plans; the server grades them and returns a permanent result URL
node submit.mjs --traces=traces.jsonl --model="grok-4" --submitter="Your Lab"
```

If your policy is not wired into `providers.mjs`, build the JSON yourself and
submit with `--file=submission.json` (`{ "model", "submitter", "results":
[{ "taskId", "actions" }] }`). Rows appear on the
[public board](https://neurarch.com/leaderboard.html) after review; your
`result.html?id=...` URL is live immediately either way.

## The action space

A policy returns `{ "actions": [ ... ] }` using the structured edit vocabulary:

| Action | Effect |
| --- | --- |
| `add_component` | add a layer, optionally spliced after an existing node |
| `add_connection` / `delete_connection` | wire / unwire two layers |
| `update_params` / `scale_params` | change layer hyperparameters |
| `delete_component` / `delete_components_matching` | remove layers (graph self-heals) |
| `replace_model` | rebuild the whole graph |

This is the same vocabulary the [Neurarch](https://neurarch.com) editor applies, so a policy that scores well here speaks a language a real tool can execute.

## How grading works

Each task carries machine-checkable constraints. A submission **passes** only if all hold:

- `forbidBlockers` — no hard structural failures (non-divisible attention heads, GQA head/kv mismatch, disconnected graph, empty graph)
- `mustReachOutput` — input actually reaches output
- `maxParams` / `minParams` — rough parameter estimate inside the budget (or band, for scaling tasks)
- `forbidActionTypes` — repair tasks forbid `replace_model` / `clear_canvas`, so a rebuild can't masquerade as a surgical fix
- `mustContainTypes` / `mustContainTypesAny` — required layer families present
- `minComponents` / `maxActions` — depth and edit-economy bounds
- `minScore` — a transparent 0..100 rubric (valid baseline + depth + nonlinearities + normalization + budget respect)

The verifier (`bench.mjs`) is deliberately simple and fully transparent: the entire grading rubric is in one readable file, so anyone can audit, reproduce, or extend it. (The Neurarch product uses a richer internal verifier; this benchmark's results are defined solely by the rubric in this repo.)

Training against this as an RL environment? Read [ANTI_GAMING.md](ANTI_GAMING.md): every degenerate strategy we tried against the grader, the constraint that blocks it, the test that pins that defense, and the measured blind spots we keep on purpose.

## Use it as a library / environment

```js
import { loadBenchmark, buildFixture, applyActions, gradeTask, scoreModel } from 'neurarch-arch-bench';

const bench = loadBenchmark();
const task = bench.tasks.find(t => t.id === 'cnn-cifar');
const start = buildFixture(bench, task.start);

const { model } = applyActions(start, myPolicyActions);  // your agent's edits
const result = gradeTask(task, model, myPolicyActions.length);
// { pass, score, params, blockers, failures }
```

`applyActions` + `scoreModel` are pure and sub-millisecond, so they double as an RL environment: state is the graph, action is an edit batch, reward is `scoreModel(...).score` (dense) or `gradeTask(...).pass` (sparse terminal).

## Unlimited tasks: the procedural generator

The 12 curated tasks are a seed. `generate.mjs` mints deterministic splits of any size from a seed, across 10 families: 6 design-from-spec (MLP, autoencoder, CNN, transformer, GQA encoder, multi-input two-tower retrieval) and 4 edit-in-place (repair a broken attention config, trim an oversized MLP under budget, grow an undersized MLP into a two-sided param band, insert normalization), where `replace_model` is forbidden so a rebuild can't masquerade as a surgical fix.

```js
import { generateCases } from 'neurarch-arch-bench/generate.mjs';
const split = generateCases(500, 123); // same (count, seed) => identical split
```

Every generated case carries its own reference solution; the test suite asserts each reference passes (no unsatisfiable tasks) and each edit-in-place start fails untouched (no vacuous tasks). Because splits are minted on demand, a held-out eval split never appears on the public web: contamination resistance by construction.

```bash
# leaderboard on a generated split instead of the curated set
node leaderboard.mjs --providers=grok --generate=50 --seed=7
```

### The frontier tier (opt-in): tasks shaped like 2026 production models

`generate-frontier.mjs` adds a separate, opt-in tier of three families built
around what labs actually design and serve: a **Mixture-of-Experts block**
(router validity: `topK <= numExperts` is a hard blocker; param band around the
reference), a **long-context encoder under a KV-cache budget** that full
attention provably cannot meet (multi-head latent attention compresses the
cache), and a **GQA retrofit**: edit an existing MHA encoder to fit a KV
budget in at most 3 actions, `replace_model` forbidden. KV budgets are graded
by the same canonical `kvBytesPerToken` formula (MHA `2d`, GQA
`2*kvHeads*headDim`, MLA latent+RoPE). The core ten families and every number
published on them are untouched.

```bash
node env-server.mjs   # then: GET /tasks?split=frontier&count=30&seed=7
```

A second opt-in tier, `split=edge` (`generate-edge.mjs`), grades **joint
on-device budgets**: design or shrink an encoder under a hard parameter
budget AND a KV-cache byte budget simultaneously (satellite, vehicle, and
hardened-compute deployments serve under exactly this pair). The shrink
family's start graph fails both budgets and must be repaired in at most 4
surgical actions, `replace_model` forbidden.

## The verifier as a tool: tool-integrated reasoning

Reasoning models are trained to call tools mid-thought. `tool_use.mjs` hands
the model the verifier as a function tool (`audit_architecture` = dry-run
grade, `submit_actions` = final answer) and measures, on identical tasks, the
model with the tool against the same model single-shot. Complementary to the
amplification study (post-hoc repair); this is in-reasoning verification.

```bash
node tool_use.mjs --self-check                                     # keyless
XAI_API_KEY=... node tool_use.mjs --provider=grok --generate=30 --seed=7
XAI_API_KEY=... node tool_use.mjs --provider=grok --generate=30 --tier=frontier
```

**First measured run** (grok-4, 2026-07-17, seed 7, 30 tasks/tier; raw rows in
`tooluse-grok.json` / `tooluse-grok-frontier.json`): generated split
**85.7% single-shot (24/28 graded) -> 100% with the tool (29/29)**, +14.3
points at a mean of 1.17 audits per task; frontier tier 96.6% -> 100%. The
single-shot arm loses tasks to free-text parse errors; the tool arm has none
by construction, because function calls are structured.

## Run it overnight: the policy ratchet

`program.md` is a contract for a coding agent, not a script: point one at the
file and leave. It optimizes `policy.md` (the system prompt, and the only file
it may edit) against pass rate on a freshly minted split, keeping a change when
the number goes up and reverting it when it does not, one row per experiment in
`results.tsv`.

```bash
# what the agent runs each step, and what you can run right now
NEURARCH_POLICY_FILE=policy.md node leaderboard.mjs --providers=reference --generate=40 --seed=11
```

Because the metric is a CPU verifier rather than a training run, an experiment
costs seconds and the whole loop needs no GPU. The loop shape is taken from
[karpathy/autoresearch](https://github.com/karpathy/autoresearch); what it
measures is legality and structure, not trained accuracy, and `program.md`
states that limit with the number behind it.

## Train on it: the RL loop

`env-server.mjs` (zero deps) serves tasks and shaped rewards over HTTP, and [`training/`](./training/) contains a TRL GRPO script plus a Colab notebook that trains a small open model against the verifier end to end: baseline pass@1 on a held-out split, train, reward curve, re-eval.

```bash
node env-server.mjs                                        # reward service :8737
python training/train_grpo.py --eval-only --seed 999 --count 64
python training/train_grpo.py --steps 300 --count 512 --seed 123 --lora
```

The server also supports multi-turn repair episodes (`POST /episode/start` /
`/episode/step`): the verifier's failure messages are the feedback, edits
accumulate on the graph, done on pass or turn budget.

There is also a [verifiers](https://github.com/PrimeIntellect-ai/verifiers)-compatible
package in [`environments/neurarch_arch_design/`](./environments/neurarch_arch_design/)
for the Prime Intellect Environments Hub. The maintained, verifiers-v1-native
taskset is [`environments/neurarch_arch_design_v1`](environments/neurarch_arch_design_v1)
(`verifiers>=0.2`, run with the `null` harness); the v0 package is frozen.

See [training/README.md](./training/README.md) for hardware notes, the reward
formula, and the **grounding study** (does the verifier's verdict predict real
PyTorch constructability and trainability? 264-graph run: blockers predicted
forward-pass failure 96/96; clean graphs constructed 80/80 and trained 90%).

## Verified reasoning traces (a data foundry)

The 2026 input for training reasoning models on verifiable rewards is verified
reasoning: problem -> chain of thought -> checked answer. [`training/reasoning_traces.mjs`](./training/reasoning_traces.mjs)
produces exactly that for this domain: `(spec -> reasoning -> design)` triples
where every design's final graph is re-graded by the deterministic verifier, so
a trace is kept ONLY if its design passes. With a provider key it is
rejection-sampled model reasoning; keyless it is reference-derived. See
[training/REASONING_DATASET_CARD.md](./training/REASONING_DATASET_CARD.md). A 327-trace claude-sonnet-4-6 set is public at
[huggingface.co/datasets/neurarch-ai/arch-reasoning-claude](https://huggingface.co/datasets/neurarch-ai/arch-reasoning-claude).

```bash
node reasoning_traces.mjs --count=500 --seed=20260708 --out=arch-reasoning        # keyless
ANTHROPIC_API_KEY=... node reasoning_traces.mjs --provider=claude --count=500     # verified, model-generated
```

## The amplification study: verifier feedback makes YOUR model better

This is the loop frontier labs train with: verifiable rewards and tool-integrated reasoning. The verifier is the tool a reasoning model calls mid-thought; the study measures the lift.


`amplify.mjs` measures, per provider, single-shot pass rate vs pass rate when
the verifier's failure messages are fed back for repair rounds. Same tasks,
same model, same prompt; the only variable is the feedback loop:

```bash
XAI_API_KEY=... ANTHROPIC_API_KEY=... GEMINI_API_KEY=... \
  node amplify.mjs --providers=grok,claude,gemini,openai,groq --generate=30 --seed=7 --turns=3
```

Output is a per-model lift table (`| model | single-shot | with verifier | lift |`).
The pro-model framing is the point: the environment's value is what it adds to
any model, not how it ranks them.

## The benchmark that grows itself

`propose.mjs` lets an LLM author new tasks, but nothing is accepted without a
**satisfiability proof**: the proposal's own reference solution must pass the
deterministic grader under always-enforced safety-net constraints. An optional
`--probe=<provider>` keeps only tasks a cheap model fails (difficulty filter).
Accepted files run anywhere the benchmark does:

```bash
ANTHROPIC_API_KEY=... node propose.mjs --provider=claude --count=20 --probe=groq --out=proposed.json
node leaderboard.mjs --providers=grok --tasks=proposed.json
```

## Arena: head-to-head duels, deterministic judge

```bash
node arena.mjs --a=grok --b=claude --generate=20 --seed=7
```

**Shareable cards.** Any run that writes JSON (`LEADERBOARD_OUT`, `AMPLIFY_OUT`, `ARENA_OUT`, `CALIBRATE_OUT`) can be rendered into a branded, self-contained SVG for the README or X: `node card.mjs board.json`. Zero dependencies; format auto-detected.

Same specs to both models, single-shot; the verifier decides each round
(pass > health score > fewer tokens). No human votes, no LLM judge, fully
reproducible from the seed. The leaderboard also reports **tokens per solved
task** per model — the cost of intelligence, not just its rank.

## Debate: a multi-agent panel, arbitrated by the verifier

```bash
node debate.mjs --self-check                                   # keyless bracket first
node debate.mjs --panel=grok,grok,grok --generate=30 --seed=7  # homogeneous panel
node debate.mjs --panel=grok,claude,deepseek --curated         # heterogeneous panel
```

Frontier inference is moving to multi-agent debate — and every debate system
needs a judge. An LLM judge's verdict is not reproducible and, in our audit,
rejects about one valid design in ten (`results/nearmiss/`); here the judge is the deterministic verifier
(same rule as the arena: pass > score > fewer tokens). N agents propose
independently, each with its own verifier-feedback repair rounds, and the
arbiter selects reproducibly. Reports solo-mean vs arbitrated best-of-N pass
rate, plus how often the agents actually diverged. `DEBATE_OUT=debate.json`
writes the full record.

## Verified SFT data, minted on demand

`training/build_sft_dataset.mjs` writes chat-format and raw JSONL where every
assistant turn is re-graded by the verifier before it is written (the build
fails otherwise). 10 families, seeded and reproducible, contamination-free by
construction. See [training/DATASET_CARD.md](./training/DATASET_CARD.md) for
the HuggingFace card. `training/star_rejection.py` closes the loop with
STaR-style rejection sampling: sample k plans, keep verifier-passing ones,
SFT on them, repeat — no labels, no reward model, no LLM judge.

## MCP: the verifier inside any agent

`mcp-server.mjs` (zero deps, stdio) exposes `audit_architecture`,
`grade_task`, and `generate_tasks` as Model Context Protocol tools, so any
MCP-capable agent gets a deterministic physics checker while writing model
code:

```bash
claude mcp add arch-bench -- node /path/to/neurarch-arch-bench/mcp-server.mjs
```

## Contributing tasks

Add an entry to `tasks.json` with a `spec`, a `start` fixture, and `constraints`, plus a known-good reference solution in `solutions.json` keyed by the task id. The test suite asserts every task is solvable by its reference, so a task that's accidentally impossible (an over-tightened constraint) fails CI instead of silently breaking the benchmark. Keep constraints machine-checkable. PRs that add tasks, harder budgets, or new layer-family requirements are welcome.

## License

MIT. Built by [neurarch-ai](https://neurarch.com).
