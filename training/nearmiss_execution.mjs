#!/usr/bin/env node
/**
 * nearmiss_execution: are the reward-model audit's near-miss negatives broken
 * by execution, or only by the verifier's definition?
 *
 * A reviewer (ICLR 2027, 3CtX) noted that the near-miss negatives are defined
 * by the same verifier the audit then calls correct. This rebuilds the exact
 * set the paper's near-miss tier used (seed 11, 200 tasks, reward_anchor.mjs's
 * nearMiss) and writes each negative, plus its passing original, in the
 * grounding-set row shape, so meta_baseline.py can run every one of them.
 *
 *   (--tier=v2 builds reward_anchor's v2 tier instead)
 *   node training/nearmiss_execution.mjs --count=200 --seed=11 --out=results/nearmiss/nm.jsonl
 *   (cd training && python3 meta_baseline.py --set ../results/nearmiss/nm.jsonl --repeats 1 --out ../results/nearmiss/nm.scored.json)
 */
import fs from 'node:fs';
import path from 'node:path';
import { applyActions, gradeTask, scoreModel } from '../bench.mjs';
import { generateCases } from '../generate.mjs';
import { nearMiss, nearMissV2 } from '../reward_anchor.mjs';

const args = Object.fromEntries(process.argv.slice(2).map(a => {
  const m = a.match(/^--([^=]+)(?:=(.*))?$/); return m ? [m[1], m[2] ?? 'true'] : [a, 'true'];
}));
const COUNT = parseInt(args.count ?? '200', 10);
const SEED = parseInt(args.seed ?? '11', 10);
const OUT = args.out ?? 'nm.jsonl';
const pickNearMiss = args.tier === 'v2' ? nearMissV2 : nearMiss;

const row = (task, model, variant, gradePass) => {
  const { score, blockers, params } = scoreModel(model, task.budget ?? {});
  return { taskId: task.id, variant, verifierScore: score, verifierBlockers: blockers, verifierPass: gradePass, params,
    graph: { name: model.name, components: model.components, connections: model.connections } };
};

// Same indexing as reward_anchor.labeledExamples: idx is the example count so
// far, which rotates the preferred corruption.
const lines = []; let idx = 0;
for (const { task, start, reference } of generateCases(COUNT, SEED)) {
  const solved = applyActions(start, reference).model;
  const types = reference.map(a => a.type);
  const pass = gradeTask(task, solved, reference.length, types).pass;
  lines.push(row(task, solved, 'original', pass)); idx++;
  const nm = pickNearMiss(task, solved, reference, idx);
  if (nm) { lines.push(row(task, nm.m, nm.kind, false)); idx++; }
}
fs.mkdirSync(path.dirname(path.resolve(OUT)), { recursive: true });
fs.writeFileSync(path.resolve(OUT), lines.map(l => JSON.stringify(l)).join('\n') + '\n');
const by = {}; for (const l of lines) by[l.variant] = (by[l.variant] ?? 0) + 1;
console.log(`Wrote ${lines.length} rows to ${OUT}`, by);
