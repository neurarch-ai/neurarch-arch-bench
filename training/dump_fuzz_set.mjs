#!/usr/bin/env node
/**
 * dump_fuzz_set: random single edits, not chosen defects.
 *
 * The grounding set's corruptions are seven families we wrote knowing what the
 * verifier checks. A reviewer (ICLR 2027, ZyGk) asked how often a broken graph
 * passes the verifier when the breakage was NOT chosen by us. This script
 * answers with edits drawn from a generic grammar that knows nothing about the
 * verifier's rules:
 *
 *   param   pick a random node with numeric params, a random numeric param,
 *           and set it to one of: v+1, v-1, 2v, floor(v/2), or a random value
 *           in [1, 1024]
 *   drop-edge   remove a random connection
 *   add-edge    add a random forward connection (from earlier to later in the
 *               reference's component order, so no cycle is introduced)
 *   drop-node   remove a random non-input, non-output node and its edges
 *
 * Every row has the same shape as dump_grounding_set.mjs, so meta_baseline.py
 * scores it against a real forward pass without changes.
 *
 *   node training/dump_fuzz_set.mjs --count=100 --per=10 --seed=7 --out=fuzz.jsonl
 */
import fs from 'node:fs';
import path from 'node:path';
import { applyActions, gradeTask, scoreModel } from '../bench.mjs';
import { generateCases } from '../generate.mjs';

const args = Object.fromEntries(process.argv.slice(2).map(a => {
  const m = a.match(/^--([^=]+)(?:=(.*))?$/); return m ? [m[1], m[2] ?? 'true'] : [a, 'true'];
}));
const COUNT = Math.max(1, parseInt(args.count ?? '100', 10) || 100);
const PER = Math.max(1, parseInt(args.per ?? '10', 10) || 10);
const SEED = parseInt(args.seed ?? '7', 10) || 7;
const OUT = args.out ?? 'fuzz.jsonl';

// mulberry32: deterministic, so the set is reproducible from the seed.
let s = SEED >>> 0;
const rand = () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const pick = (xs) => xs[Math.floor(rand() * xs.length)];

function rebind(m) {
  const byId = new Map(m.components.map(c => [c.id, c]));
  for (const c of m.components) { c.inputs = []; c.outputs = []; }
  for (const cn of m.connections) { byId.get(cn.from)?.outputs.push(cn.to); byId.get(cn.to)?.inputs.push(cn.from); }
  return m;
}

const EDITS = {
  param(model) {
    const m = structuredClone(model);
    const cands = m.components.filter(c => c.type !== 'input' && c.type !== 'output' &&
      Object.values(c.params ?? {}).some(v => typeof v === 'number'));
    if (!cands.length) return null;
    const c = pick(cands);
    const key = pick(Object.keys(c.params).filter(k => typeof c.params[k] === 'number'));
    const v = c.params[key];
    const nv = pick([v + 1, v - 1, v * 2, Math.floor(v / 2), 1 + Math.floor(rand() * 1024)]);
    if (nv === v) return null;
    c.params[key] = nv;
    return { m, detail: `${c.type}.${key} ${v} -> ${nv}` };
  },
  'drop-edge'(model) {
    if (model.connections.length < 2) return null;
    const m = structuredClone(model);
    const i = Math.floor(rand() * m.connections.length);
    const [gone] = m.connections.splice(i, 1);
    return { m: rebind(m), detail: `drop ${gone.from} -> ${gone.to}` };
  },
  'add-edge'(model) {
    const m = structuredClone(model);
    const ids = m.components.map(c => c.id);
    const have = new Set(m.connections.map(c => `${c.from}>${c.to}`));
    const pairs = [];
    for (let i = 0; i < ids.length; i++) for (let j = i + 1; j < ids.length; j++) {
      const a = m.components[i], b = m.components[j];
      if (a.type === 'output' || b.type === 'input' || have.has(`${a.id}>${b.id}`)) continue;
      pairs.push([a.id, b.id]);
    }
    if (!pairs.length) return null;
    const [from, to] = pick(pairs);
    m.connections.push({ from, to });
    return { m: rebind(m), detail: `add ${from} -> ${to}` };
  },
  'drop-node'(model) {
    const m = structuredClone(model);
    const inner = m.components.filter(c => c.type !== 'input' && c.type !== 'output');
    if (inner.length < 2) return null;
    const gone = pick(inner);
    m.components = m.components.filter(c => c !== gone);
    m.connections = m.connections.filter(c => c.from !== gone.id && c.to !== gone.id);
    return { m: rebind(m), detail: `drop ${gone.type} ${gone.id}` };
  },
};
// Param edits are the most varied, so they get half the draws.
const EDIT_KINDS = ['param', 'param', 'param', 'drop-edge', 'add-edge', 'drop-node'];

function record(task, model, variant, detail) {
  const { score, blockers, params } = scoreModel(model, task.budget ?? {});
  const grade = gradeTask(task, model, 0, []);
  return {
    taskId: task.id, variant, detail,
    verifierScore: score, verifierBlockers: blockers, verifierPass: grade.pass, params,
    graph: { name: model.name, components: model.components, connections: model.connections },
  };
}

const lines = [];
for (const { task, start, reference } of generateCases(COUNT, SEED)) {
  const applied = applyActions(start, reference);
  if (applied.errors.length) continue;
  const clean = applied.model;
  lines.push(record(task, clean, 'clean', ''));
  let made = 0, tries = 0;
  while (made < PER && tries < PER * 20) {
    tries++;
    const kind = pick(EDIT_KINDS);
    const hit = EDITS[kind](clean);
    if (!hit) continue;
    lines.push(record(task, hit.m, kind, hit.detail));
    made++;
  }
}

fs.writeFileSync(path.resolve(OUT), lines.map(l => JSON.stringify(l)).join('\n') + '\n');
const by = {};
for (const l of lines) by[l.variant] = (by[l.variant] ?? 0) + 1;
console.log(`Wrote ${lines.length} graphs to ${OUT}`);
console.log(Object.entries(by).map(([v, n]) => `  ${v}: ${n}`).join('\n'));
