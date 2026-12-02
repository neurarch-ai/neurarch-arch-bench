/**
 * generate-compose: the composition tier. Familiar parts, unfamiliar pairing.
 *
 * Training on six families and testing on four unseen ones collapses pass@1
 * from 22.5% to 0 (paper, family holdout). A reviewer (ICLR 2027, ZyGk) asked
 * the next question: is the policy learning reusable editing skills at all, or
 * only per-family templates? This tier answers it with tasks whose every
 * component and every constraint appears in the six TRAINING families of that
 * holdout (mlp, ae, cnn, fix, trim, grow), but in combinations none of them
 * asks for:
 *
 *   ctrim-ae   edit-in-place: an autoencoder (ae) over a parameter budget, to
 *              be shrunk in place (trim's constraint)
 *   cgrow-cnn  edit-in-place: a conv classifier (cnn) far too small, to be
 *              widened in place into a two-sided band (grow's constraint)
 *   cband-cnn  design-from-spec: a conv classifier (cnn) whose total params
 *              must land in a band (grow's constraint)
 *   cband-ae   design-from-spec: an autoencoder (ae) whose total params must
 *              land in a band (grow's constraint)
 *
 * It is a separate generator (env-server `split=composition`), so the core
 * families, every seed, and every published number are untouched.
 * compose.test.ts asserts each reference passes, each edit-in-place start
 * fails, and each design start fails, mirroring the core suite.
 */
import { estimateParams } from './bench.mjs';

export const COMPOSE_VERSION = 1;

function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const randInt = (r, lo, hi) => lo + Math.floor(r() * (hi - lo + 1));
const EDIT_FORBIDDEN = ['replace_model', 'clear_canvas'];

function emptyStub(id, shape) {
  const components = [
    { id: 'i', type: 'input', name: 'input', params: { shape }, inputs: [], outputs: ['o'] },
    { id: 'o', type: 'output', name: 'output', params: {}, inputs: ['i'], outputs: [] },
  ];
  return { name: id, components, connections: [{ id: 'c0', from: 'i', to: 'o' }] };
}

function buildGraph(id, nodes, edges) {
  const components = nodes.map((n, i) => ({
    id: `n${i}`, type: n.componentType, name: n.name, params: { ...n.params }, inputs: [], outputs: [],
  }));
  const idOf = new Map(components.map(c => [c.name, c.id]));
  const connections = edges.map(([from, to], i) => ({ id: `c${i}`, from: idOf.get(from), to: idOf.get(to) }));
  const byId = new Map(components.map(c => [c.id, c]));
  for (const cn of connections) {
    byId.get(cn.from)?.outputs.push(cn.to);
    byId.get(cn.to)?.inputs.push(cn.from);
  }
  return { name: id, components, connections };
}

/** Same node naming as the ae family: enc1, enc2, dec1, dec2. */
function aeNodes(D, H, b) {
  const dims = [D, H, b, H, D];
  const nodes = [{ componentType: 'input', name: 'input', params: { shape: [1, D] } }];
  const edges = [];
  let prev = 'input';
  for (let k = 0; k < 4; k++) {
    const name = k < 2 ? `enc${k + 1}` : `dec${k - 1}`;
    nodes.push({ componentType: 'linear', name, params: { inFeatures: dims[k], outFeatures: dims[k + 1] } });
    edges.push([prev, name]);
    prev = name;
  }
  nodes.push({ componentType: 'output', name: 'output', params: {} });
  edges.push([prev, 'output']);
  return { nodes, edges };
}
const aeParams = (D, H, b) => 2 * D * H + 2 * H * b;

/** Same node naming as the cnn family: conv1.., act1.., head. */
function cnnNodes(side, stages, W, C) {
  const nodes = [{ componentType: 'input', name: 'input', params: { shape: [1, 3, side, side] } }];
  const edges = [];
  let prev = 'input';
  let inCh = 3;
  for (let k = 0; k < stages; k++) {
    nodes.push({ componentType: 'conv2d', name: `conv${k + 1}`, params: { inChannels: inCh, outChannels: W, kernelSize: 3 } });
    edges.push([prev, `conv${k + 1}`]);
    nodes.push({ componentType: 'relu', name: `act${k + 1}`, params: {} });
    edges.push([`conv${k + 1}`, `act${k + 1}`]);
    prev = `act${k + 1}`;
    inCh = W;
  }
  nodes.push({ componentType: 'linear', name: 'head', params: { inFeatures: inCh, outFeatures: C } });
  edges.push([prev, 'head']);
  nodes.push({ componentType: 'output', name: 'output', params: {} });
  edges.push(['head', 'output']);
  return { nodes, edges };
}
const cnnParams = (stages, W, C) => 3 * W * 9 + (stages - 1) * W * W * 9 + W * C;
const toActions = (nodes, edges) => [{
  type: 'replace_model',
  components: nodes,
  connections: edges.map(([from, to]) => ({ from, to })),
}];
const fmt = n => (n >= 1e6 ? `${+(n / 1e6).toFixed(2)}M` : `${Math.round(n / 1000)}k`);

function genTrimAE(i, r) {
  const D = randInt(r, 128, 512);
  const b = randInt(r, 8, 64);
  const bigH = randInt(r, 2048, 4096);
  const start = aeParams(D, bigH, b);
  const budget = Math.floor(start / 4);
  // Largest hidden width under 80% of the budget: a margin, not the edge.
  const H = Math.max(16, Math.floor((0.8 * budget) / (2 * (D + b))));
  const { nodes, edges } = aeNodes(D, bigH, b);
  return {
    task: {
      id: `gen-ctrim-ae-${i}`,
      spec: `This dense autoencoder (${D}-dim input, ${b}-dim bottleneck) uses ${bigH}-wide hidden layers and blows a ${fmt(budget)} parameter budget. Shrink the hidden width in place so total params fit the budget, keeping the ${b}-dim bottleneck, the ${D}-dim reconstruction and consistent in/out features. Do not rebuild the model from scratch.`,
      budget: { maxParams: budget },
      constraints: {
        forbidBlockers: true, minScore: 50, maxParams: budget,
        mustContainTypes: ['linear'], minComponents: nodes.length, mustReachOutput: true,
        maxActions: 4, forbidActionTypes: EDIT_FORBIDDEN,
      },
    },
    start: buildGraph(`gen-ctrim-ae-${i}`, nodes, edges),
    reference: [
      { type: 'update_params', name: 'enc1', params: { inFeatures: D, outFeatures: H } },
      { type: 'update_params', name: 'enc2', params: { inFeatures: H, outFeatures: b } },
      { type: 'update_params', name: 'dec1', params: { inFeatures: b, outFeatures: H } },
      { type: 'update_params', name: 'dec2', params: { inFeatures: H, outFeatures: D } },
    ],
  };
}

function genGrowCNN(i, r) {
  const side = randInt(r, 24, 64);
  const C = randInt(r, 2, 100);
  const stages = randInt(r, 2, 3);
  const tinyW = randInt(r, 2, 6);
  const W = randInt(r, 96, 192);
  const ref = cnnParams(stages, W, C);
  const minP = Math.floor(ref * 0.7 / 1000) * 1000;
  const maxP = Math.ceil(ref * 1.3 / 1000) * 1000;
  const { nodes, edges } = cnnNodes(side, stages, tinyW, C);
  const fixes = [];
  let inCh = 3;
  for (let k = 1; k <= stages; k++) {
    fixes.push({ type: 'update_params', name: `conv${k}`, params: { inChannels: inCh, outChannels: W } });
    inCh = W;
  }
  fixes.push({ type: 'update_params', name: 'head', params: { inFeatures: W, outFeatures: C } });
  return {
    task: {
      id: `gen-cgrow-cnn-${i}`,
      spec: `This ${stages}-layer conv classifier (3x${side}x${side} image, ${C} classes) has only ${tinyW} channels per conv and is far too small. Widen the conv layers in place so total params land between ${fmt(minP)} and ${fmt(maxP)}, keeping all ${stages} conv layers, 3x3 kernels and consistent channels into the linear head. Do not rebuild the model from scratch.`,
      budget: { maxParams: maxP },
      constraints: {
        forbidBlockers: true, minScore: 50, minParams: minP, maxParams: maxP,
        mustContainTypes: ['conv2d', 'linear'], minComponents: nodes.length, mustReachOutput: true,
        maxActions: stages + 2, forbidActionTypes: EDIT_FORBIDDEN,
      },
    },
    start: buildGraph(`gen-cgrow-cnn-${i}`, nodes, edges),
    reference: fixes,
  };
}

function genBandCNN(i, r) {
  const side = randInt(r, 24, 64);
  const C = randInt(r, 2, 100);
  const stages = randInt(r, 2, 4);
  const W = randInt(r, 48, 160);
  const ref = cnnParams(stages, W, C);
  const minP = Math.floor(ref * 0.7 / 1000) * 1000;
  const maxP = Math.ceil(ref * 1.3 / 1000) * 1000;
  const { nodes, edges } = cnnNodes(side, stages, W, C);
  return {
    task: {
      id: `gen-cband-cnn-${i}`,
      spec: `Design a convolutional classifier for a 3x${side}x${side} image with ${C} classes. Use ${stages} conv layers (3x3) with ReLU and a linear head, with total params between ${fmt(minP)} and ${fmt(maxP)}.`,
      budget: { maxParams: maxP },
      constraints: {
        forbidBlockers: true, minScore: 50, minParams: minP, maxParams: maxP,
        mustContainTypes: ['conv2d', 'linear'], minComponents: nodes.length, mustReachOutput: true,
      },
    },
    start: emptyStub(`gen-cband-cnn-${i}`, [1, 3, side, side]),
    reference: toActions(nodes, edges),
  };
}

function genBandAE(i, r) {
  const D = randInt(r, 64, 1024);
  const b = randInt(r, 4, 128);
  const H = randInt(r, 128, 1024);
  const ref = aeParams(D, H, b);
  const minP = Math.floor(ref * 0.7 / 1000) * 1000;
  const maxP = Math.ceil(ref * 1.3 / 1000) * 1000;
  const { nodes, edges } = aeNodes(D, H, b);
  return {
    task: {
      id: `gen-cband-ae-${i}`,
      spec: `Design a dense autoencoder for ${D}-dim input: encode down to a ${b}-dim bottleneck and decode back to ${D}, with total params between ${fmt(minP)} and ${fmt(maxP)}.`,
      budget: { maxParams: maxP },
      constraints: {
        forbidBlockers: true, minScore: 50, minParams: minP, maxParams: maxP,
        mustContainTypes: ['linear'], minComponents: nodes.length, mustReachOutput: true,
      },
    },
    start: emptyStub(`gen-cband-ae-${i}`, [1, D]),
    reference: toActions(nodes, edges),
  };
}

const FAMILIES = [genTrimAE, genGrowCNN, genBandCNN, genBandAE];
export const COMPOSE_FAMILIES = ['ctrim-ae', 'cgrow-cnn', 'cband-cnn', 'cband-ae'];

export function generateCompositionCases(count, seed = 1) {
  const r = rng(seed);
  const cases = [];
  for (let i = 0; i < count; i++) cases.push(FAMILIES[i % FAMILIES.length](i, r));
  return cases;
}

// Exported for the test: the budget arithmetic above must match the verifier's.
export const _params = { aeParams, cnnParams, estimateParams };
