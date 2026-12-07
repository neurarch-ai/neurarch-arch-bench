import { describe, it, expect } from 'vitest';
// @ts-expect-error plain ESM module without types
import { applyActions, gradeTask } from './bench.mjs';
// @ts-expect-error plain ESM module without types
import { generateCompositionCases, COMPOSE_FAMILIES } from './generate-compose.mjs';
// @ts-expect-error plain ESM module without types
import { generateCases } from './generate.mjs';

const familyOf = (id: string) => id.replace(/^gen-/, '').replace(/-\d+$/, '');

describe('composition tier (seen parts, unseen pairing)', () => {
  it('is deterministic for a given seed', () => {
    expect(JSON.stringify(generateCompositionCases(8, 42))).toBe(JSON.stringify(generateCompositionCases(8, 42)));
  });

  it('cycles through all four families, and none collides with a core family id', () => {
    const fams = new Set(generateCompositionCases(8, 7).map((c: any) => familyOf(c.task.id)));
    expect([...fams].sort()).toEqual([...COMPOSE_FAMILIES].sort());
    const core = new Set(generateCases(10, 1).map((c: any) => familyOf(c.task.id)));
    for (const f of COMPOSE_FAMILIES) expect(core.has(f)).toBe(false);
  });

  it('uses only layer types the six training families of the holdout use', () => {
    const seen = new Set<string>();
    for (const { task, start, reference } of generateCases(60, 3)) {
      if (!['mlp', 'ae', 'cnn', 'fix', 'trim', 'grow'].includes(familyOf(task.id))) continue;
      for (const c of applyActions(start, reference).model.components) seen.add(c.type);
    }
    for (const { start, reference } of generateCompositionCases(40, 3)) {
      for (const c of applyActions(start, reference).model.components) {
        expect(seen.has(c.type), `${c.type} is not in the six training families`).toBe(true);
      }
    }
  });

  it('every reference solution passes its task (400 cases)', () => {
    for (const { task, start, reference } of generateCompositionCases(400, 123)) {
      const applied = applyActions(start, reference);
      expect(applied.errors, `${task.id} apply errors: ${applied.errors.join('; ')}`).toEqual([]);
      const result = gradeTask(task, applied.model, reference.length, reference.map((a: any) => a.type));
      expect(result.pass, `${task.id} failed: ${result.failures.join('; ')}`).toBe(true);
    }
  });

  it('every start graph fails its own task before any edit', () => {
    for (const { task, start } of generateCompositionCases(200, 9)) {
      expect(gradeTask(task, start, 0, []).pass, `${task.id} passed with no edit at all`).toBe(false);
    }
  });

  it('a band task is two-sided: a tiny but valid autoencoder fails it', () => {
    const c = generateCompositionCases(8, 5).find((x: any) => familyOf(x.task.id) === 'cband-ae')!;
    const tiny = applyActions(c.start, [{ type: 'replace_model', components: [
      { componentType: 'input', name: 'input', params: c.start.components[0].params },
      { componentType: 'linear', name: 'enc1', params: { inFeatures: c.start.components[0].params.shape[1], outFeatures: 2 } },
      { componentType: 'linear', name: 'dec1', params: { inFeatures: 2, outFeatures: c.start.components[0].params.shape[1] } },
      { componentType: 'output', name: 'output', params: {} },
    ], connections: [{ from: 'input', to: 'enc1' }, { from: 'enc1', to: 'dec1' }, { from: 'dec1', to: 'output' }] }]).model;
    const result = gradeTask(c.task, tiny, 1, ['replace_model']);
    expect(result.pass).toBe(false);
    expect(result.failures.join('; ')).toMatch(/param/i);
  });

  it('edit-in-place families reject replace_model', () => {
    for (const fam of ['ctrim-ae', 'cgrow-cnn']) {
      const c = generateCompositionCases(8, 17).find((x: any) => familyOf(x.task.id) === fam)!;
      const result = gradeTask(c.task, c.start, 1, ['replace_model']);
      expect(result.pass).toBe(false);
      expect(result.failures.join('; ')).toContain('forbidden action');
    }
  });

  it('spec distinctness holds at scale', () => {
    const specs = generateCompositionCases(2000, 1).map((c: any) => c.task.spec);
    expect(new Set(specs).size).toBeGreaterThan(1800);
  });
});
