/**
 * build_heldout_repair — repair prompts from a policy's OWN failed replies.
 *
 * Reads an eval dump (train_grpo.py --dump) and writes one repair row per
 * failed task, in the format train_grpo.py --repair-prompts reads. The attempt
 * is what the policy actually said; the failures are what the verifier said
 * about it. --feedback=failed-only replaces the failure list with one line, the
 * equal-budget control from results/selfcorrect (the bit, not the list).
 *
 *   node training/build_heldout_repair.mjs --dump=d.jsonl --seed=999 --count=512 \
 *        --feedback=verifier|failed-only --out=rows.jsonl
 */
import fs from 'node:fs';
import { serializeModel } from '../bench.mjs';
import { generateCases } from '../generate.mjs';

const args = Object.fromEntries(process.argv.slice(2).map(a => {
  const m = a.match(/^--([^=]+)(?:=(.*))?$/); return m ? [m[1], m[2] ?? 'true'] : [a, 'true'];
}));
const SEED = parseInt(args.seed ?? '999', 10);
const COUNT = parseInt(args.count ?? '512', 10);
const FEEDBACK = args.feedback ?? 'verifier';
if (!['verifier', 'failed-only'].includes(FEEDBACK)) throw new Error(`unknown --feedback ${FEEDBACK}`);

const cases = generateCases(COUNT, SEED);
const byId = new Map(cases.map((c, index) => [c.task.id, { c, index }]));
const rows = [];
let passed = 0, unparsed = 0;
for (const line of fs.readFileSync(args.dump, 'utf8').split('\n')) {
  if (!line.trim()) continue;
  const d = JSON.parse(line);
  if (d.pass) { passed += 1; continue; }
  const hit = byId.get(d.id);
  if (!hit) throw new Error(`task ${d.id} is not in generateCases(${COUNT}, ${SEED})`);
  const parsed = d.parsed && Array.isArray(d.actions);
  if (!parsed) unparsed += 1;
  const failures = !parsed
    ? ['the previous reply was not a parseable actions JSON']
    : FEEDBACK === 'verifier' ? d.failures : ['the design did not pass'];
  rows.push(JSON.stringify({
    seed: SEED, count: COUNT, index: hit.index,
    task_id: d.id, spec: hit.c.task.spec,
    observation: serializeModel(hit.c.start),
    attempt: parsed ? d.actions : [], failures, feedback: FEEDBACK,
  }));
}
fs.writeFileSync(args.out, rows.join('\n') + '\n');
console.log(`${rows.length} repair rows (${unparsed} from unparseable replies), ${passed} already passing, feedback=${FEEDBACK}`);
