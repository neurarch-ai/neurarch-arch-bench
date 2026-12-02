#!/usr/bin/env node
/**
 * time_verifier — wall-clock cost of the verifier on the grounding set, to sit
 * next to the PyTorch arms in meta_baseline.py. Same machine, one thread.
 *
 *   node training/time_verifier.mjs g.jsonl
 */
import fs from 'node:fs';
import { scoreModel } from '../bench.mjs';

const file = process.argv[2] ?? 'grounding_set.jsonl';
const entries = fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l));
const REPEATS = 50;
// Warm the JIT on the whole set once; a verifier inside a reward loop is warm.
for (const e of entries) scoreModel({ ...e.graph }, {});
const per = [];
for (const e of entries) {
  const model = { ...e.graph };
  const t0 = process.hrtime.bigint();
  for (let i = 0; i < REPEATS; i++) scoreModel(model, {});
  per.push(Number(process.hrtime.bigint() - t0) / 1e6 / REPEATS);
}
per.sort((a, b) => a - b);
const med = per[Math.floor(per.length / 2)];
const p95 = per[Math.floor(0.95 * (per.length - 1))];
console.log(JSON.stringify({ n: per.length, medianMs: +med.toFixed(4), p95Ms: +p95.toFixed(4) }));
