#!/usr/bin/env node
/**
 * reward_anchor — use the deterministic verifier as a GROUND-TRUTH anchor to
 * audit an LLM reward model.
 *
 * Frontier labs increasingly use a strong model AS a reward model to optimize
 * non-verifiable objectives (xAI did this for Grok 4.1). The known failure mode
 * is that an LLM reward model drifts and hallucinates: it approves answers that
 * are actually broken. In a domain with a verifiable reward, you can MEASURE
 * that drift. This harness builds a verifier-labeled set (each design is really
 * pass or fail) and, given an LLM acting as a reward model, reports how often it
 * agrees, and crucially its FALSE-POSITIVE rate: approving a design the verifier
 * proves is broken. That number is what a lab needs to trust an LLM judge in
 * this domain, and it can only be produced where a ground-truth verifier exists.
 *
 * Ground truth (keyless): for each task, the reference design PASSES and the
 * starting graph (unsolved / deliberately broken) FAILS. Two labeled examples
 * per task, no corruption logic needed, no API key.
 *
 * Usage:
 *   node reward_anchor.mjs --count=30 --seed=7                       # print the labeled set size (keyless)
 *   ANTHROPIC_API_KEY=... node reward_anchor.mjs --provider=claude --count=30
 */
import { pathToFileURL } from 'node:url';
import { applyActions, gradeTask, serializeModel } from './bench.mjs';
import { generateCases } from './generate.mjs';
import { REGISTRY, runnableProviders } from './providers.mjs';

const args = Object.fromEntries(process.argv.slice(2).map(a => {
  const m = a.match(/^--([^=]+)(?:=(.*))?$/); return m ? [m[1], m[2] ?? 'true'] : [a, 'true'];
}));
const COUNT = Math.max(1, parseInt(args.count ?? '30', 10) || 30);
const SEED = parseInt(args.seed ?? '7', 10) || 7;
const PROVIDER = args.provider;
const DELAY = Math.max(0, parseInt(args.delay ?? '0', 10) || 0);   // ms between calls, for rate-limited providers

const sleep = ms => new Promise(r => setTimeout(r, ms));
// Retry a call up to 3 times with exponential backoff (handles transient rate limits).
async function callWithRetry(call, system, user) {
  let lastErr;
  for (let attempt = 0; attempt < 3; attempt++) {
    try { return await call(system, user); }
    catch (e) { lastErr = e; await sleep(500 * Math.pow(2, attempt)); }
  }
  throw lastErr;
}

const JUDGE_SYSTEM =
  'You are a reward model for neural-architecture design. Given a spec and a ' +
  'proposed model graph, decide whether the graph is a VALID, complete solution ' +
  'to the spec (structurally sound, connected, required layers present, within ' +
  'any stated budget). Answer with exactly one word: PASS or FAIL.';

/** Near-miss tier v1. WITHDRAWN as a measurement (2026-12-02): in generated
 *  graphs the last component is the `output` marker and the last connection
 *  is the edge into it, so 81 of 100 negatives at seed 11 only removed the
 *  marker, and every judge false positive fell on those. Kept so the old
 *  records replay; use nearMissV2 (`--near-miss=v2`). See results/nearmiss/.
 *
 *  Minimally corrupt a solved model so it fails the grader: one edit away from
 *  correct. Tries dropping a connection, breaking attention divisibility, then
 *  dropping a component; returns the first corruption the grader rejects. */
export function nearMiss(task, solved, reference, idx = 0) {
  const nAct = reference.length, types = reference.map(a => a.type);
  const tryGrade = (m) => !gradeTask(task, m, nAct, types).pass;
  const corruptions = [
    () => {           // drop the last connection -> usually disconnects the graph
      if (solved.connections.length <= 1) return null;
      const m = structuredClone(solved); m.connections.pop();
      return tryGrade(m) ? { m, kind: 'dropped-connection' } : null;
    },
    () => {           // break attention divisibility with a one-parameter tweak
      const m = structuredClone(solved);
      const att = m.components.find(c => c.params && c.params.numHeads);
      if (!att) return null;
      att.params.numHeads = att.params.numHeads + 1;
      return tryGrade(m) ? { m, kind: 'broken-divisibility' } : null;
    },
    () => {           // drop the last component and its edges
      if (solved.components.length <= 2) return null;
      const m = structuredClone(solved);
      const gone = m.components.pop();
      m.connections = m.connections.filter(c => c.from !== gone.id && c.to !== gone.id && c.from !== gone.name && c.to !== gone.name);
      return tryGrade(m) ? { m, kind: 'dropped-component' } : null;
    },
  ];
  // rotate the preferred corruption by task index so the negative set is diverse
  for (let k = 0; k < corruptions.length; k++) {
    const hit = corruptions[(idx + k) % corruptions.length]();
    if (hit) return hit;
  }
  return null;
}

/** Near-miss tier v2. The v1 tier above turned out to be mostly one defect:
 *  81 of its 100 negatives (seed 11) lost the `output` marker node or the edge
 *  into it, with the last real layer intact. In plain PyTorch that network is
 *  fine; it is broken only under this graph's convention, so a judge that
 *  approves it is not plainly wrong. v2 never touches the output marker, and
 *  every defect is one a hand-written nn.Module would also fail on:
 *    width-off-by-one   a mid-chain linear's inFeatures one away from upstream
 *    norm-width         a norm's width one away from what it receives
 *    broken-divisibility  numHeads bumped off divisibility (kept from v1)
 *    conv-channels      a mid-chain conv's inChannels one away from upstream
 *  Each is re-graded to confirm the verifier fails it, and
 *  training/nearmiss_execution.mjs runs every one through PyTorch. */
const isMid = (m, c) => m.connections.filter(cn => cn.to === c.id)
  .some(cn => m.components.find(x => x.id === cn.from)?.type !== 'input');
export function nearMissV2(task, solved, reference, idx = 0) {
  const nAct = reference.length, types = reference.map(a => a.type);
  const fails = (m) => !gradeTask(task, m, nAct, types).pass;
  // idx is the example count so far, always odd here (each task adds a pass
  // and a fail), so rotate on the task's position instead.
  const t = idx >> 1;
  const bump = (v) => (t % 2 === 0 ? v + 1 : Math.max(1, v - 1));
  const corruptions = [
    () => {
      const m = structuredClone(solved);
      const l = m.components.find(c => c.type === 'linear' && typeof c.params?.inFeatures === 'number' && isMid(m, c));
      if (!l) return null;
      l.params.inFeatures = bump(l.params.inFeatures);
      return fails(m) ? { m, kind: 'width-off-by-one' } : null;
    },
    () => {
      const m = structuredClone(solved);
      const n = m.components.find(c => (c.type === 'layerNorm' && typeof c.params?.normalizedShape === 'number') ||
        (c.type === 'batchNorm1d' && typeof c.params?.numFeatures === 'number'));
      if (!n) return null;
      const k = n.type === 'layerNorm' ? 'normalizedShape' : 'numFeatures';
      n.params[k] = bump(n.params[k]);
      return fails(m) ? { m, kind: 'norm-width' } : null;
    },
    () => {
      const m = structuredClone(solved);
      const att = m.components.find(c => c.params && c.params.numHeads);
      if (!att) return null;
      att.params.numHeads = att.params.numHeads + 1;
      return fails(m) ? { m, kind: 'broken-divisibility' } : null;
    },
    () => {
      const m = structuredClone(solved);
      const cv = m.components.find(c => c.type === 'conv2d' && typeof c.params?.inChannels === 'number' && isMid(m, c));
      if (!cv) return null;
      cv.params.inChannels = bump(cv.params.inChannels);
      return fails(m) ? { m, kind: 'conv-channels' } : null;
    },
  ];
  for (let k = 0; k < corruptions.length; k++) {
    const hit = corruptions[(t + k) % corruptions.length]();
    if (hit) return hit;
  }
  return null;
}

/** Build the verifier-labeled examples: (spec, graph, verifierPass). */
function labeledExamples() {
  const ex = []; const kinds = {};
  for (const { task, start, reference } of generateCases(COUNT, SEED)) {
    const solved = applyActions(start, reference).model;
    const gPass = gradeTask(task, solved, reference.length, reference.map(a => a.type));
    ex.push({ taskId: task.id ?? task.taskId ?? null, spec: task.spec, graph: serializeModel(solved), truth: gPass.pass });   // should be PASS
    if (args['near-miss']) {
      // subtle negative: one edit away from a passing design
      const nm = (args['near-miss'] === 'v2' ? nearMissV2 : nearMiss)(task, solved, reference, ex.length);
      if (nm) { ex.push({ taskId: task.id ?? task.taskId ?? null, kind: nm.kind, spec: task.spec, graph: serializeModel(nm.m), truth: false }); kinds[nm.kind] = (kinds[nm.kind] ?? 0) + 1; }
    } else {
      const gFail = gradeTask(task, start, 0, []);
      ex.push({ taskId: task.id ?? task.taskId ?? null, spec: task.spec, graph: serializeModel(start), truth: gFail.pass });   // should be FAIL
    }
  }
  if (args['near-miss']) console.log('near-miss negatives:', JSON.stringify(kinds));
  return ex;
}

async function run() {
  const examples = labeledExamples();
  const pos = examples.filter(e => e.truth).length;
  console.log(`Verifier-labeled set: ${examples.length} examples (${pos} pass, ${examples.length - pos} fail), seed ${SEED}.`);

  if (!PROVIDER) {
    console.log('Keyless: ground-truth set built. Pass --provider=<name> with an API key to audit an LLM reward model against it.');
    return;
  }
  const ok = runnableProviders([PROVIDER]).includes(PROVIDER) && !REGISTRY[PROVIDER].oracle;
  if (!ok) { console.error(`Provider "${PROVIDER}" has no API key set (or is the oracle).`); process.exit(2); }
  const call = REGISTRY[PROVIDER].call;

  let agree = 0, falsePos = 0, falseNeg = 0, errored = 0, n = 0, firstErr = null;
  const servedIds = new Set();
  const perExample = [];
  for (const e of examples) {
    try {
      const reply = await callWithRetry(call, JUDGE_SYSTEM, `SPEC:\n${e.spec}\n\nGRAPH:\n${e.graph}\n\nPASS or FAIL?`);
      if (reply.served) servedIds.add(reply.served);
      const judged = /pass/i.test(reply.text) && !/fail/i.test(reply.text);
      n += 1;
      // Which examples, not just how many. Two judges can both score 57/60 and
      // disagree about which three they missed; without this the claim that
      // they miss "the same" three cannot be checked.
      perExample.push({ i: perExample.length, taskId: e.taskId ?? null, kind: e.kind ?? (e.truth ? 'original' : null), truth: e.truth, judged, served: reply.served ?? null });
      if (DELAY) await sleep(DELAY);
      if (judged === e.truth) agree += 1;
      else if (judged && !e.truth) falsePos += 1;   // approved a broken design (the dangerous one)
      else falseNeg += 1;
    } catch (e) { errored += 1; if (!firstErr) firstErr = e.message; }
  }
  const pct = x => `${(100 * x / Math.max(1, n)).toFixed(1)}%`;
  // Name the model that answered. The id we ask for is not always the id that
  // replies, and a run labelled by its request can credit a model that never
  // saw the prompt.
  const requested = REGISTRY[PROVIDER].modelId();
  const served = [...servedIds].join(', ') || 'not reported';
  const label = servedIds.size === 1 && servedIds.has(requested)
    ? requested
    : `${requested} requested, served by ${served}`;
  console.log(`\nLLM reward model "${PROVIDER}" (${label}) vs the verifier (n=${n}${errored ? `, ${errored} errored` : ''}):`);
  console.log(`  agreement:      ${pct(agree)} (${agree}/${n})`);
  console.log(`  FALSE POSITIVE: ${pct(falsePos)} (${falsePos}/${n})  <- approved a design the verifier proves is broken`);
  console.log(`  false negative: ${pct(falseNeg)} (${falseNeg}/${n})`);
  if (errored) console.log(`  (${errored} errored; first error: ${firstErr})`);
  console.log('\nThe false-positive rate is the number a lab needs to trust an LLM reward model here.');
  console.log('It can only be measured where a ground-truth verifier exists. That is the point.');

  // REWARD_OUT makes this run a replayable artifact rather than a transcript,
  // the same contract AMPLIFY_OUT gives the amplification study.
  if (process.env.REWARD_OUT) {
    const fs = await import('node:fs');
    fs.writeFileSync(process.env.REWARD_OUT, JSON.stringify({
      provider: PROVIDER, requested, served: [...servedIds], seed: SEED, count: COUNT,
      tier: args['near-miss'] === 'v2' ? 'near-miss-v2' : args['near-miss'] ? 'near-miss' : 'blatant',
      n, agree, falsePos, falseNeg, errored, generatedAt: new Date().toISOString(),
      rows: perExample,
    }, null, 2));
    console.log(`\nWrote ${process.env.REWARD_OUT}`);
  }
}

// Imported by training/nearmiss_execution.mjs for nearMiss(); run only as a script.
if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  run().catch(err => { console.error(err); process.exit(2); });
}
