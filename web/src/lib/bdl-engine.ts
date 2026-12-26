/**
 * Real In-Browser Bayesian Deep Learning Engine (TypeScript)
 *
 * Implements analytical backpropagation & inference for 1D Heteroscedastic Regression
 * directly inside the user's browser:
 *  1. Deterministic MLP (MAP + Heteroscedastic NLL)
 *  2. MC Dropout (Gal & Ghahramani, 2016)
 *  3. Bayes by Backprop / Mean-Field VI with Local Reparameterization Trick (Blundell et al., 2015)
 *  4. Last-Layer Laplace Approximation via exact GGN Hessian inverse (MacKay, 1992; Daxberger et al., 2021)
 *  5. Deep Ensembles (Lakshminarayanan et al., 2017)
 */

import { BdlHyperparams, DataPoint1D, RegressionCurvePoint, RegressionRunResult } from "./types";

// Seeded PRNG (Mulberry32) for deterministic, reproducible experiments
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

const sigmoid = (x: number) => 1 / (1 + Math.exp(-Math.max(-35, Math.min(35, x))));
const softplus = (x: number) => (x > 25 ? x : Math.log1p(Math.exp(Math.max(-35, x))));
const tanhFn = (x: number) => Math.tanh(x);
const dTanh = (x: number) => {
  const t = Math.tanh(x);
  return 1 - t * t;
};

export function trueFunction1D(x: number): number {
  return Math.sin(1.8 * x) + 0.35 * Math.cos(3.2 * x) + 0.15 * x;
}

export function trueNoiseStd1D(x: number, noiseScale = 1.0): number {
  return noiseScale * (0.08 + 0.2 / (1 + Math.exp(-2.5 * (x - 0.5))));
}

export function generateDefault1DDataset(nPerCluster = 45, noiseScale = 1.0, seed = 42): DataPoint1D[] {
  const rng = mulberry32(seed);
  const pts: DataPoint1D[] = [];
  for (let i = 0; i < nPerCluster; i++) {
    const x = -2.5 + rng() * 2.1; // [-2.5, -0.4]
    const y = trueFunction1D(x) + randn(rng) * trueNoiseStd1D(x, noiseScale);
    pts.push({ x: Number(x.toFixed(4)), y: Number(y.toFixed(4)) });
  }
  for (let i = 0; i < nPerCluster; i++) {
    const x = 0.8 + rng() * 1.8; // [0.8, 2.6]
    const y = trueFunction1D(x) + randn(rng) * trueNoiseStd1D(x, noiseScale);
    pts.push({ x: Number(x.toFixed(4)), y: Number(y.toFixed(4)) });
  }
  return pts.sort((a, b) => a.x - b.x);
}

// ---------------------------------------------------------------------------
// 2-Hidden-Layer Standard / MC-Dropout / Laplace MLP (1 -> H -> H -> 2)
// ---------------------------------------------------------------------------

interface MLPWeights {
  W1: number[]; // H (1 x H)
  b1: number[]; // H
  W2: number[]; // H*H
  b2: number[]; // H
  W3: number[]; // H*2
  b3: number[]; // 2
}

function initMLP(H: number, rng: () => number): MLPWeights {
  const s1 = Math.sqrt(2 / (1 + H));
  const s2 = Math.sqrt(2 / (H + H));
  const s3 = Math.sqrt(2 / (H + 2));
  return {
    W1: Array.from({ length: H }, () => randn(rng) * s1),
    b1: Array(H).fill(0),
    W2: Array.from({ length: H * H }, () => randn(rng) * s2),
    b2: Array(H).fill(0),
    W3: Array.from({ length: H * 2 }, () => randn(rng) * s3),
    b3: [0, -2.0],
  };
}

function trainStandardMLP(
  xs: number[],
  ys: number[],
  H: number,
  epochs: number,
  lr: number,
  dropoutRate: number,
  weightDecay: number,
  seed: number
): { w: MLPWeights; losses: { epoch: number; loss: number }[] } {
  const rng = mulberry32(seed);
  const w = initMLP(H, rng);
  const N = xs.length;

  // Flatten params for Adam
  const flatLen = H + H + H * H + H + H * 2 + 2;
  const m = new Float64Array(flatLen);
  const v = new Float64Array(flatLen);
  const losses: { epoch: number; loss: number }[] = [];

  const getFlat = (): number[] => [...w.W1, ...w.b1, ...w.W2, ...w.b2, ...w.W3, ...w.b3];
  const setFlat = (arr: number[]) => {
    let o = 0;
    for (let i = 0; i < H; i++) w.W1[i] = arr[o++];
    for (let i = 0; i < H; i++) w.b1[i] = arr[o++];
    for (let i = 0; i < H * H; i++) w.W2[i] = arr[o++];
    for (let i = 0; i < H; i++) w.b2[i] = arr[o++];
    for (let i = 0; i < H * 2; i++) w.W3[i] = arr[o++];
    for (let i = 0; i < 2; i++) w.b3[i] = arr[o++];
  };

  for (let ep = 1; ep <= epochs; ep++) {
    const gW1 = new Float64Array(H);
    const gb1 = new Float64Array(H);
    const gW2 = new Float64Array(H * H);
    const gb2 = new Float64Array(H);
    const gW3 = new Float64Array(H * 2);
    const gb3 = new Float64Array(2);
    let totalLoss = 0;
    const keep = 1 - dropoutRate;

    for (let n = 0; n < N; n++) {
      const x = xs[n];
      const y = ys[n];

      // Layer 1
      const z1 = new Float64Array(H);
      const a1 = new Float64Array(H);
      const m1 = new Float64Array(H);
      for (let j = 0; j < H; j++) {
        z1[j] = x * w.W1[j] + w.b1[j];
        let act = tanhFn(z1[j]);
        if (dropoutRate > 0) {
          m1[j] = rng() < keep ? 1 / keep : 0;
          act *= m1[j];
        } else {
          m1[j] = 1;
        }
        a1[j] = act;
      }

      // Layer 2
      const z2 = new Float64Array(H);
      const a2 = new Float64Array(H);
      const m2 = new Float64Array(H);
      for (let j = 0; j < H; j++) {
        let sum = w.b2[j];
        for (let i = 0; i < H; i++) sum += a1[i] * w.W2[i * H + j];
        z2[j] = sum;
        let act = tanhFn(sum);
        if (dropoutRate > 0) {
          m2[j] = rng() < keep ? 1 / keep : 0;
          act *= m2[j];
        } else {
          m2[j] = 1;
        }
        a2[j] = act;
      }

      // Output layer: [mu, raw_lv]
      let mu = w.b3[0];
      let rawLv = w.b3[1];
      for (let i = 0; i < H; i++) {
        mu += a2[i] * w.W3[i * 2];
        rawLv += a2[i] * w.W3[i * 2 + 1];
      }
      const sigLv = sigmoid(rawLv);
      const lv = -6 + 9 * sigLv;
      const variance = Math.exp(lv);
      const diff = mu - y;
      totalLoss += 0.5 * lv + (0.5 * diff * diff) / variance + 0.5 * Math.log(2 * Math.PI);

      const dMu = diff / variance / N;
      const dRawLv = ((0.5 - (0.5 * diff * diff) / variance) / N) * 9 * sigLv * (1 - sigLv);

      gb3[0] += dMu;
      gb3[1] += dRawLv;

      const da2 = new Float64Array(H);
      for (let i = 0; i < H; i++) {
        gW3[i * 2] += a2[i] * dMu;
        gW3[i * 2 + 1] += a2[i] * dRawLv;
        da2[i] = (dMu * w.W3[i * 2] + dRawLv * w.W3[i * 2 + 1]) * m2[i] * dTanh(z2[i]);
      }

      const da1 = new Float64Array(H);
      for (let j = 0; j < H; j++) {
        gb2[j] += da2[j];
        for (let i = 0; i < H; i++) {
          gW2[i * H + j] += a1[i] * da2[j];
          da1[i] += da2[j] * w.W2[i * H + j];
        }
      }

      for (let j = 0; j < H; j++) {
        const dz1 = da1[j] * m1[j] * dTanh(z1[j]);
        gW1[j] += x * dz1;
        gb1[j] += dz1;
      }
    }

    // Weight decay + Adam step
    for (let i = 0; i < H; i++) gW1[i] += weightDecay * w.W1[i];
    for (let i = 0; i < H * H; i++) gW2[i] += weightDecay * w.W2[i];
    for (let i = 0; i < H * 2; i++) gW3[i] += weightDecay * w.W3[i];

    const params = getFlat();
    const grads = [...gW1, ...gb1, ...gW2, ...gb2, ...gW3, ...gb3];
    const b1c = 1 - Math.pow(0.9, ep);
    const b2c = 1 - Math.pow(0.999, ep);
    for (let i = 0; i < flatLen; i++) {
      const g = Math.max(-8, Math.min(8, grads[i]));
      m[i] = 0.9 * m[i] + 0.1 * g;
      v[i] = 0.999 * v[i] + 0.001 * g * g;
      params[i] -= (lr * (m[i] / b1c)) / (Math.sqrt(v[i] / b2c) + 1e-8);
    }
    setFlat(params);

    if (ep === 1 || ep % Math.max(1, Math.floor(epochs / 30)) === 0 || ep === epochs) {
      losses.push({ epoch: ep, loss: Number((totalLoss / N).toFixed(4)) });
    }
  }
  return { w, losses };
}

function forwardStandardMLP(
  w: MLPWeights,
  H: number,
  x: number,
  dropoutRate = 0,
  rng?: () => number
): { mu: number; aleatoricVar: number; features: number[] } {
  const keep = 1 - dropoutRate;
  const a1 = new Array<number>(H);
  for (let j = 0; j < H; j++) {
    let act = tanhFn(x * w.W1[j] + w.b1[j]);
    if (dropoutRate > 0 && rng) act *= rng() < keep ? 1 / keep : 0;
    a1[j] = act;
  }
  const a2 = new Array<number>(H);
  for (let j = 0; j < H; j++) {
    let s = w.b2[j];
    for (let i = 0; i < H; i++) s += a1[i] * w.W2[i * H + j];
    let act = tanhFn(s);
    if (dropoutRate > 0 && rng) act *= rng() < keep ? 1 / keep : 0;
    a2[j] = act;
  }
  let mu = w.b3[0];
  let rawLv = w.b3[1];
  for (let i = 0; i < H; i++) {
    mu += a2[i] * w.W3[i * 2];
    rawLv += a2[i] * w.W3[i * 2 + 1];
  }
  const lv = -6 + 9 * sigmoid(rawLv);
  return { mu, aleatoricVar: Math.exp(lv), features: [...a2, 1.0] };
}

// Gauss-Jordan matrix inversion for Last-Layer Laplace (small matrix D x D, D = H + 1)
function invertMatrix(A: number[][]): number[][] {
  const n = A.length;
  const M = A.map((row, i) => [
    ...row,
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);
  for (let i = 0; i < n; i++) {
    let pivot = i;
    for (let r = i + 1; r < n; r++) {
      if (Math.abs(M[r][i]) > Math.abs(M[pivot][i])) pivot = r;
    }
    [M[i], M[pivot]] = [M[pivot], M[i]];
    const diag = M[i][i] || 1e-8;
    for (let c = 0; c < 2 * n; c++) M[i][c] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const f = M[r][i];
      for (let c = 0; c < 2 * n; c++) M[r][c] -= f * M[i][c];
    }
  }
  return M.map((row) => row.slice(n));
}

// ---------------------------------------------------------------------------
// Bayes by Backprop (1 -> H -> H -> 2) with Weight-Space Reparameterization
// ---------------------------------------------------------------------------

function runBayesByBackprop1D(
  xs: number[],
  ys: number[],
  xGrid: number[],
  H: number,
  epochs: number,
  lr: number,
  priorSigma: number,
  klWeight: number,
  mcSamples: number,
  seed: number
): {
  means: number[];
  aleatoricStds: number[];
  epistemicStds: number[];
  samplePaths: number[][];
  losses: { epoch: number; loss: number }[];
} {
  const rng = mulberry32(seed);
  const N = xs.length;
  const nParams = H + H + H * H + H + H * 2 + 2;
  const muP = new Float64Array(nParams);
  const rhoP = new Float64Array(nParams).fill(-3.0);

  // Xavier-like init for means
  const s1 = Math.sqrt(2 / (1 + H));
  const s2 = Math.sqrt(2 / (H + H));
  const s3 = Math.sqrt(2 / (H + 2));
  let o = 0;
  for (let i = 0; i < H; i++) muP[o++] = randn(rng) * s1;
  o += H; // b1
  for (let i = 0; i < H * H; i++) muP[o++] = randn(rng) * s2;
  o += H; // b2
  for (let i = 0; i < H * 2; i++) muP[o++] = randn(rng) * s3;
  muP[o + 1] = -2.0; // b3 log_var

  const m = new Float64Array(nParams * 2);
  const v = new Float64Array(nParams * 2);
  const losses: { epoch: number; loss: number }[] = [];
  const sp2 = priorSigma * priorSigma;

  const unpack = (arr: Float64Array): MLPWeights => {
    let idx = 0;
    const W1 = Array.from(arr.slice(idx, (idx += H)));
    const b1 = Array.from(arr.slice(idx, (idx += H)));
    const W2 = Array.from(arr.slice(idx, (idx += H * H)));
    const b2 = Array.from(arr.slice(idx, (idx += H)));
    const W3 = Array.from(arr.slice(idx, (idx += H * 2)));
    const b3 = Array.from(arr.slice(idx, (idx += 2)));
    return { W1, b1, W2, b2, W3, b3 };
  };

  for (let ep = 1; ep <= epochs; ep++) {
    const klScale = Math.min(1, ep / Math.max(1, epochs * 0.2));
    const klFactor = (klWeight * klScale) / N;

    // Sample weight vector once per step via Reparameterization Trick w = mu + softplus(rho) * eps
    const eps = new Float64Array(nParams);
    const sig = new Float64Array(nParams);
    const wSample = new Float64Array(nParams);
    for (let i = 0; i < nParams; i++) {
      eps[i] = randn(rng);
      sig[i] = softplus(rhoP[i]) + 1e-5;
      wSample[i] = muP[i] + sig[i] * eps[i];
    }
    const w = unpack(wSample);

    const gW1 = new Float64Array(H);
    const gb1 = new Float64Array(H);
    const gW2 = new Float64Array(H * H);
    const gb2 = new Float64Array(H);
    const gW3 = new Float64Array(H * 2);
    const gb3 = new Float64Array(2);
    let dataLoss = 0;

    for (let n = 0; n < N; n++) {
      const x = xs[n];
      const y = ys[n];
      const z1 = new Float64Array(H);
      const a1 = new Float64Array(H);
      for (let j = 0; j < H; j++) {
        z1[j] = x * w.W1[j] + w.b1[j];
        a1[j] = tanhFn(z1[j]);
      }
      const z2 = new Float64Array(H);
      const a2 = new Float64Array(H);
      for (let j = 0; j < H; j++) {
        let s = w.b2[j];
        for (let i = 0; i < H; i++) s += a1[i] * w.W2[i * H + j];
        z2[j] = s;
        a2[j] = tanhFn(s);
      }
      let mu = w.b3[0];
      let rawLv = w.b3[1];
      for (let i = 0; i < H; i++) {
        mu += a2[i] * w.W3[i * 2];
        rawLv += a2[i] * w.W3[i * 2 + 1];
      }
      const sigLv = sigmoid(rawLv);
      const lv = -6 + 9 * sigLv;
      const variance = Math.exp(lv);
      const diff = mu - y;
      dataLoss += 0.5 * lv + (0.5 * diff * diff) / variance + 0.5 * Math.log(2 * Math.PI);

      const dMu = diff / variance / N;
      const dRawLv = ((0.5 - (0.5 * diff * diff) / variance) / N) * 9 * sigLv * (1 - sigLv);
      gb3[0] += dMu;
      gb3[1] += dRawLv;

      const da2 = new Float64Array(H);
      for (let i = 0; i < H; i++) {
        gW3[i * 2] += a2[i] * dMu;
        gW3[i * 2 + 1] += a2[i] * dRawLv;
        da2[i] = (dMu * w.W3[i * 2] + dRawLv * w.W3[i * 2 + 1]) * dTanh(z2[i]);
      }
      const da1 = new Float64Array(H);
      for (let j = 0; j < H; j++) {
        gb2[j] += da2[j];
        for (let i = 0; i < H; i++) {
          gW2[i * H + j] += a1[i] * da2[j];
          da1[i] += da2[j] * w.W2[i * H + j];
        }
      }
      for (let j = 0; j < H; j++) {
        const dz1 = da1[j] * dTanh(z1[j]);
        gW1[j] += x * dz1;
        gb1[j] += dz1;
      }
    }

    const gData = [...gW1, ...gb1, ...gW2, ...gb2, ...gW3, ...gb3];
    let klTotal = 0;
    const b1c = 1 - Math.pow(0.9, ep);
    const b2c = 1 - Math.pow(0.999, ep);

    for (let i = 0; i < nParams; i++) {
      const s = sig[i];
      const muVal = muP[i];
      klTotal += Math.log(priorSigma / s) + (s * s + muVal * muVal) / (2 * sp2) - 0.5;

      const gMu = Math.max(-8, Math.min(8, gData[i] + klFactor * (muVal / sp2)));
      const dSigDRho = sigmoid(rhoP[i]);
      const gRho = Math.max(-8, Math.min(8, (gData[i] * eps[i] + klFactor * (s / sp2 - 1 / s)) * dSigDRho));

      // Adam on mu
      m[i] = 0.9 * m[i] + 0.1 * gMu;
      v[i] = 0.999 * v[i] + 0.001 * gMu * gMu;
      muP[i] -= (lr * (m[i] / b1c)) / (Math.sqrt(v[i] / b2c) + 1e-8);

      // Adam on rho
      const ri = nParams + i;
      m[ri] = 0.9 * m[ri] + 0.1 * gRho;
      v[ri] = 0.999 * v[ri] + 0.001 * gRho * gRho;
      rhoP[i] -= (lr * (m[ri] / b1c)) / (Math.sqrt(v[ri] / b2c) + 1e-8);
    }

    if (ep === 1 || ep % Math.max(1, Math.floor(epochs / 30)) === 0 || ep === epochs) {
      losses.push({ epoch: ep, loss: Number((dataLoss / N + klFactor * klTotal).toFixed(4)) });
    }
  }

  // Monte Carlo predictive sampling
  const G = xGrid.length;
  const mus: number[][] = Array.from({ length: mcSamples }, () => Array(G).fill(0));
  const varsA: number[][] = Array.from({ length: mcSamples }, () => Array(G).fill(0));
  const predRng = mulberry32(seed + 777);

  for (let s = 0; s < mcSamples; s++) {
    const wVec = new Float64Array(nParams);
    for (let i = 0; i < nParams; i++) {
      wVec[i] = muP[i] + (softplus(rhoP[i]) + 1e-5) * randn(predRng);
    }
    const wObj = unpack(wVec);
    for (let g = 0; g < G; g++) {
      const out = forwardStandardMLP(wObj, H, xGrid[g]);
      mus[s][g] = out.mu;
      varsA[s][g] = out.aleatoricVar;
    }
  }

  const means: number[] = [];
  const aleatoricStds: number[] = [];
  const epistemicStds: number[] = [];
  for (let g = 0; g < G; g++) {
    let mean = 0;
    let avgVarA = 0;
    for (let s = 0; s < mcSamples; s++) {
      mean += mus[s][g];
      avgVarA += varsA[s][g];
    }
    mean /= mcSamples;
    avgVarA /= mcSamples;
    let epVar = 0;
    for (let s = 0; s < mcSamples; s++) {
      const d = mus[s][g] - mean;
      epVar += d * d;
    }
    epVar /= mcSamples;
    means.push(mean);
    aleatoricStds.push(Math.sqrt(avgVarA));
    epistemicStds.push(Math.sqrt(epVar));
  }

  return {
    means,
    aleatoricStds,
    epistemicStds,
    samplePaths: mus.slice(0, Math.min(8, mcSamples)),
    losses,
  };
}

// ---------------------------------------------------------------------------
// Public Runner for Live Browser BDL Playground
// ---------------------------------------------------------------------------

export function runLiveRegressionExperiment(
  points: DataPoint1D[],
  hp: BdlHyperparams
): RegressionRunResult {
  const t0 = performance.now();
  const xsRaw = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const meanX = xsRaw.reduce((a, b) => a + b, 0) / Math.max(1, xsRaw.length);
  const stdX = Math.sqrt(xsRaw.reduce((a, b) => a + (b - meanX) ** 2, 0) / Math.max(1, xsRaw.length)) || 1;
  const xs = xsRaw.map((x) => (x - meanX) / stdX);

  const G = 96;
  const xGridRaw = Array.from({ length: G }, (_, i) => -3.8 + (7.6 * i) / (G - 1));
  const xGrid = xGridRaw.map((x) => (x - meanX) / stdX);

  const H = hp.hiddenUnits;
  let means: number[] = [];
  let aleatoricStds: number[] = [];
  let epistemicStds: number[] = [];
  let samplePaths: number[][] = [];
  let lossHistory: { epoch: number; loss: number }[] = [];

  if (hp.method === "Deterministic MLP") {
    const res = trainStandardMLP(xs, ys, H, hp.epochs, hp.learningRate, 0.0, 5e-4, 42);
    lossHistory = res.losses;
    for (let g = 0; g < G; g++) {
      const out = forwardStandardMLP(res.w, H, xGrid[g]);
      means.push(out.mu);
      aleatoricStds.push(Math.sqrt(out.aleatoricVar));
      epistemicStds.push(0);
    }
    samplePaths = [means];
  } else if (hp.method === "MC Dropout") {
    const res = trainStandardMLP(xs, ys, H, hp.epochs, hp.learningRate, hp.dropoutRate, 5e-4, 43);
    lossHistory = res.losses;
    const T = hp.mcSamples;
    const predRng = mulberry32(999);
    const mus: number[][] = Array.from({ length: T }, () => Array(G).fill(0));
    const varsA: number[][] = Array.from({ length: T }, () => Array(G).fill(0));
    for (let t = 0; t < T; t++) {
      for (let g = 0; g < G; g++) {
        const out = forwardStandardMLP(res.w, H, xGrid[g], hp.dropoutRate, predRng);
        mus[t][g] = out.mu;
        varsA[t][g] = out.aleatoricVar;
      }
    }
    for (let g = 0; g < G; g++) {
      const mean = mus.reduce((acc, row) => acc + row[g], 0) / T;
      const avgVarA = varsA.reduce((acc, row) => acc + row[g], 0) / T;
      const epVar = mus.reduce((acc, row) => acc + (row[g] - mean) ** 2, 0) / T;
      means.push(mean);
      aleatoricStds.push(Math.sqrt(avgVarA));
      epistemicStds.push(Math.sqrt(epVar));
    }
    samplePaths = mus.slice(0, Math.min(8, T));
  } else if (hp.method === "Bayes by Backprop") {
    const res = runBayesByBackprop1D(
      xs,
      ys,
      xGrid,
      H,
      hp.epochs,
      hp.learningRate,
      hp.priorSigma,
      hp.klWeight,
      hp.mcSamples,
      44
    );
    means = res.means;
    aleatoricStds = res.aleatoricStds;
    epistemicStds = res.epistemicStds;
    samplePaths = res.samplePaths;
    lossHistory = res.losses;
  } else if (hp.method === "Laplace Approx.") {
    const res = trainStandardMLP(xs, ys, H, hp.epochs, hp.learningRate, 0.0, 1e-3, 45);
    lossHistory = res.losses;
    const D = H + 1;
    const tau = 1.0 / (hp.priorSigma * hp.priorSigma);
    const Hmat: number[][] = Array.from({ length: D }, (_, i) =>
      Array.from({ length: D }, (_, j) => (i === j ? tau : 0))
    );
    for (let n = 0; n < xs.length; n++) {
      const out = forwardStandardMLP(res.w, H, xs[n]);
      const invVar = 1 / Math.max(1e-3, out.aleatoricVar);
      const phi = out.features;
      for (let i = 0; i < D; i++) {
        for (let j = 0; j < D; j++) {
          Hmat[i][j] += invVar * phi[i] * phi[j];
        }
      }
    }
    const Sigma = invertMatrix(Hmat);
    for (let g = 0; g < G; g++) {
      const out = forwardStandardMLP(res.w, H, xGrid[g]);
      const phi = out.features;
      let epVar = 0;
      for (let i = 0; i < D; i++) {
        let rowSum = 0;
        for (let j = 0; j < D; j++) rowSum += Sigma[i][j] * phi[j];
        epVar += phi[i] * rowSum;
      }
      means.push(out.mu);
      aleatoricStds.push(Math.sqrt(out.aleatoricVar));
      epistemicStds.push(Math.sqrt(Math.max(0, epVar)));
    }
    samplePaths = [means];
  } else {
    // Deep Ensembles
    const M = hp.ensembleSize;
    const mus: number[][] = Array.from({ length: M }, () => Array(G).fill(0));
    const varsA: number[][] = Array.from({ length: M }, () => Array(G).fill(0));
    for (let m = 0; m < M; m++) {
      const res = trainStandardMLP(xs, ys, H, hp.epochs, hp.learningRate, 0.0, 5e-4, 100 + m * 37);
      if (m === 0) lossHistory = res.losses;
      for (let g = 0; g < G; g++) {
        const out = forwardStandardMLP(res.w, H, xGrid[g]);
        mus[m][g] = out.mu;
        varsA[m][g] = out.aleatoricVar;
      }
    }
    for (let g = 0; g < G; g++) {
      const mean = mus.reduce((acc, row) => acc + row[g], 0) / M;
      const avgVarA = varsA.reduce((acc, row) => acc + row[g], 0) / M;
      const epVar = mus.reduce((acc, row) => acc + (row[g] - mean) ** 2, 0) / M;
      means.push(mean);
      aleatoricStds.push(Math.sqrt(avgVarA));
      epistemicStds.push(Math.sqrt(epVar));
    }
    samplePaths = mus.slice(0, Math.min(8, M));
  }

  const curve: RegressionCurvePoint[] = xGridRaw.map((x, i) => {
    const tot = Math.sqrt(aleatoricStds[i] ** 2 + epistemicStds[i] ** 2);
    return {
      x: Number(x.toFixed(3)),
      yTrue: Number(trueFunction1D(x).toFixed(4)),
      mean: Number(means[i].toFixed(4)),
      aleatoricStd: Number(aleatoricStds[i].toFixed(4)),
      epistemicStd: Number(epistemicStds[i].toFixed(4)),
      totalStd: Number(tot.toFixed(4)),
      upper95: Number((means[i] + 1.96 * tot).toFixed(4)),
      lower95: Number((means[i] - 1.96 * tot).toFixed(4)),
      upperAleatoric: Number((means[i] + 1.96 * aleatoricStds[i]).toFixed(4)),
      lowerAleatoric: Number((means[i] - 1.96 * aleatoricStds[i]).toFixed(4)),
    };
  });

  // Compute summary metrics on training points (ID) + gap + OOD
  const interp = (xTarget: number) => {
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < curve.length; i++) {
      const d = Math.abs(curve[i].x - xTarget);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    return curve[best];
  };

  let sqErr = 0;
  let nllSum = 0;
  let covered = 0;
  for (const p of points) {
    const c = interp(p.x);
    const err = p.y - c.mean;
    sqErr += err * err;
    const v = Math.max(1e-4, c.totalStd * c.totalStd);
    nllSum += 0.5 * Math.log(2 * Math.PI * v) + (0.5 * err * err) / v;
    if (p.y >= c.lower95 && p.y <= c.upper95) covered++;
  }

  const idPts = curve.filter((c) => (c.x >= -2.5 && c.x <= -0.4) || (c.x >= 0.8 && c.x <= 2.6));
  const gapPts = curve.filter((c) => c.x > -0.4 && c.x < 0.8);
  const oodPts = curve.filter((c) => c.x < -2.6 || c.x > 2.7);
  const avg = (arr: RegressionCurvePoint[]) =>
    arr.reduce((s, c) => s + c.epistemicStd, 0) / Math.max(1, arr.length);

  const epId = avg(idPts);
  const epGap = avg(gapPts);
  const epOod = avg(oodPts);

  return {
    method: hp.method,
    curve,
    samplePaths,
    lossHistory,
    metrics: {
      rmseId: Number(Math.sqrt(sqErr / Math.max(1, points.length)).toFixed(4)),
      nllId: Number((nllSum / Math.max(1, points.length)).toFixed(4)),
      picp95: Number((covered / Math.max(1, points.length)).toFixed(4)),
      epistemicId: Number(epId.toFixed(4)),
      epistemicGap: Number(epGap.toFixed(4)),
      epistemicOod: Number(epOod.toFixed(4)),
      epistemicRatioOodId: Number((epOod / Math.max(epId, 1e-4)).toFixed(2)),
      trainTimeMs: Math.round(performance.now() - t0),
    },
  };
}
