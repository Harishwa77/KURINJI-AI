import {
  CalibrationSummary,
  ClusterNoveltyType,
  ClusterSummary,
  ColumnMapping,
  ConflictType,
  PipelineConfig,
  PipelineRunResult,
  PredictionRow,
  RocPoint,
  RunAuditSummary,
  SampleEvidence,
  ScorecardRow,
  TriageStatus,
} from '../types/mission02';
import { ParsedTable } from './csvParser';
import { HABITAT_PRIOR_TABLE, MANDATORY_COLUMNS } from './missionData';
import {
  extractAudioFeatures,
  extractImageFeatures,
  ExtractedAudioFeatures,
  ExtractedImageFeatures,
} from './signalExtract';

export const DEFAULT_PIPELINE_CONFIG: PipelineConfig = {
  autoCalibrate: true,
  subcentersPerClass: 3,
  debiasStrength: 0.82,
  cosineEdgeThreshold: 0.56,
  minClusterSize: 3,
  bootstrapRuns: 20,
  knownConfMin: 0.65,
  knownOodMax: 0.48,
  unknownOodMin: 0.54,
  unknownNoveltyMin: 0.52,
  noiseSnrMaxDb: -2.0,
  noiseBlurMax: 0.22,
  noiseBioEnergyMax: 0.36,
  ecoPlausibilityMin: 0.18,
  conflictProbGapMin: 0.32,
  baseWeightAudio: 0.48,
  baseWeightImage: 0.37,
  baseWeightMeta: 0.15,
  unknownLabelKeywords: 'unknown,unseen,novel,uncatalogued',
};

function l2Norm(v: number[]): number[] {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  const n = Math.sqrt(s);
  if (n < 1e-8) return v.map(() => 0);
  return v.map((x) => x / n);
}

function dot(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  let s = 0;
  for (let i = 0; i < len; i++) s += a[i] * b[i];
  return s;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  if (sorted.length === 1) return sorted[0];
  const idx = clamp((p / 100) * (sorted.length - 1), 0, sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  const frac = idx - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

function meanAndStd(values: number[]): { mean: number; std: number } {
  if (values.length === 0) return { mean: 0, std: 0 };
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const variance = values.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / values.length;
  return { mean, std: Math.sqrt(variance) };
}

function softmaxTemp(logits: number[], temp: number): number[] {
  const t = Math.max(0.15, temp);
  const maxL = Math.max(...logits);
  const exps = logits.map((l) => Math.exp((l - maxL) / t));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

function energyOodScore(logits: number[], temp = 1.0): number {
  if (logits.length === 0) return 0.72;
  const scaled = logits.map((l) => l / Math.max(0.2, temp));
  const m = Math.max(...scaled);
  const sumExp = scaled.reduce((a, b) => a + Math.exp(b - m), 0) + 1e-12;
  const freeEnergy = -(m + Math.log(sumExp));
  // Calibrated sigmoid centered near typical cosine-scaled energy
  return Math.max(0, Math.min(1, 1 / (1 + Math.exp(-0.85 * (freeEnergy + 2.6)))));
}

function parseVectorCell(cell: string | undefined): number[] | null {
  if (!cell) return null;
  const trimmed = cell.trim();
  if (!trimmed) return null;
  try {
    const parsed = JSON.parse(trimmed);
    if (Array.isArray(parsed) && parsed.length > 0 && parsed.every((x) => typeof x === 'number' && Number.isFinite(x))) {
      return l2Norm(parsed);
    }
  } catch {
    // Fallback comma/space separated vector
    const parts = trimmed
      .replace(/^\[|\]$/g, '')
      .split(/[\s,;]+/)
      .map(Number)
      .filter((x) => Number.isFinite(x));
    if (parts.length >= 4) return l2Norm(parts);
  }
  return null;
}

/** Deterministic string-seeded hash vector ONLY used as fallback metadata representation */
function encodeEcologyVector(
  lat: number | null,
  lon: number | null,
  habitat: string | null,
  season: string | null,
  elevation: number | null,
  allHabitats: string[],
  allSeasons: string[]
): number[] {
  const feats: number[] = [];
  const freqs = [1, 2, 4, 8];
  const missLatLon = lat === null || lon === null ? 1 : 0;
  if (!missLatLon) {
    const nLat = (lat! - 11.41) / 0.5;
    const nLon = (lon! - 76.69) / 0.5;
    for (const k of freqs) {
      feats.push(
        Math.sin(Math.PI * k * nLat),
        Math.cos(Math.PI * k * nLat),
        Math.sin(Math.PI * k * nLon),
        Math.cos(Math.PI * k * nLon)
      );
    }
  } else {
    for (let i = 0; i < freqs.length * 4; i++) feats.push(0);
  }
  allHabitats.forEach((h) => feats.push(h === habitat ? 1 : 0));
  allSeasons.forEach((s) => feats.push(s === season ? 1 : 0));
  feats.push(elevation !== null ? (elevation - 2000) / 800 : 0);
  feats.push(missLatLon, habitat ? 0 : 1, season ? 0 : 1);
  return l2Norm(feats);
}

/** K-Means++ multi-prototype sub-center bank builder per class */
function fitSubcenters(vecs: number[][], kMax: number): number[][] {
  if (vecs.length === 0) return [];
  const k = Math.min(kMax, vecs.length);
  if (k <= 1) {
    const dim = vecs[0].length;
    const mean = new Array(dim).fill(0);
    vecs.forEach((v) => v.forEach((x, d) => (mean[d] += x)));
    return [l2Norm(mean)];
  }
  const centers: number[][] = [vecs[0].slice()];
  // Deterministic farthest-first k-means++ seeding
  while (centers.length < k) {
    let bestIdx = 0;
    let bestDist = -1;
    for (let i = 0; i < vecs.length; i++) {
      let minD = Infinity;
      for (const c of centers) {
        const d = 1 - dot(vecs[i], c);
        if (d < minD) minD = d;
      }
      if (minD > bestDist) {
        bestDist = minD;
        bestIdx = i;
      }
    }
    centers.push(vecs[bestIdx].slice());
  }
  // 8 Lloyd refinement iterations on unit hypersphere
  const dim = vecs[0].length;
  for (let iter = 0; iter < 8; iter++) {
    const sums = centers.map(() => new Array(dim).fill(0));
    const counts = new Array(k).fill(0);
    for (const v of vecs) {
      let bestC = 0;
      let bestSim = -Infinity;
      for (let c = 0; c < k; c++) {
        const sim = dot(v, centers[c]);
        if (sim > bestSim) {
          bestSim = sim;
          bestC = c;
        }
      }
      counts[bestC]++;
      for (let d = 0; d < dim; d++) sums[bestC][d] += v[d];
    }
    for (let c = 0; c < k; c++) {
      if (counts[c] > 0) centers[c] = l2Norm(sums[c]);
    }
  }
  return centers;
}

/** Optimize temperature scalar T minimizing Negative Log-Likelihood (cross-entropy) */
function optimizeTemperature(logitRows: number[][], targetIdx: number[]): { temp: number; eceBefore: number; eceAfter: number } {
  if (logitRows.length < 3) {
    return { temp: 1.3, eceBefore: 0, eceAfter: 0 };
  }
  const nll = (t: number) => {
    let loss = 0;
    for (let i = 0; i < logitRows.length; i++) {
      const probs = softmaxTemp(logitRows[i], t);
      loss += -Math.log(Math.max(1e-7, probs[targetIdx[i]]));
    }
    return loss / logitRows.length;
  };
  const ece = (t: number) => {
    const bins = 8;
    const binCount = new Array(bins).fill(0);
    const binConf = new Array(bins).fill(0);
    const binAcc = new Array(bins).fill(0);
    for (let i = 0; i < logitRows.length; i++) {
      const probs = softmaxTemp(logitRows[i], t);
      let best = 0;
      for (let c = 1; c < probs.length; c++) if (probs[c] > probs[best]) best = c;
      const conf = probs[best];
      const b = Math.min(bins - 1, Math.floor(conf * bins));
      binCount[b]++;
      binConf[b] += conf;
      binAcc[b] += best === targetIdx[i] ? 1 : 0;
    }
    let err = 0;
    for (let b = 0; b < bins; b++) {
      if (binCount[b] > 0) {
        err += (binCount[b] / logitRows.length) * Math.abs(binAcc[b] / binCount[b] - binConf[b] / binCount[b]);
      }
    }
    return err;
  };

  let bestT = 1.0;
  let bestLoss = nll(1.0);
  // Keep floor at 0.65 so softmax is not over-sharpened on compact (e.g. 16-D) embeddings
  for (let t = 0.65; t <= 3.6001; t += 0.05) {
    const l = nll(t);
    if (l < bestLoss) {
      bestLoss = l;
      bestT = Number(t.toFixed(2));
    }
  }
  return {
    temp: bestT,
    eceBefore: Number(ece(1.0).toFixed(3)),
    eceAfter: Number(ece(bestT).toFixed(3)),
  };
}

/** Group-mean CORAL-lite debiasing to remove recorder/mic/camera shifts */
function debiasByGroup(vecs: number[][], groups: string[], strength: number): { debiased: number[][]; varReductionPct: number } {
  if (vecs.length < 3) return { debiased: vecs, varReductionPct: 0 };
  const dim = vecs[0].length;
  const globalMean = new Array(dim).fill(0);
  vecs.forEach((v) => v.forEach((x, d) => (globalMean[d] += x / vecs.length)));

  const byGroup = new Map<string, number[]>();
  groups.forEach((g, i) => {
    if (!byGroup.has(g)) byGroup.set(g, []);
    byGroup.get(g)!.push(i);
  });

  const groupMeanDist = (arr: number[][]) => {
    const gm = new Array(dim).fill(0);
    arr.forEach((v) => v.forEach((x, d) => (gm[d] += x / arr.length)));
    let total = 0;
    let counted = 0;
    byGroup.forEach((idxs) => {
      if (idxs.length >= 2) {
        const m = new Array(dim).fill(0);
        idxs.forEach((idx) => arr[idx].forEach((x, d) => (m[d] += x / idxs.length)));
        let sq = 0;
        for (let d = 0; d < dim; d++) sq += (m[d] - gm[d]) * (m[d] - gm[d]);
        total += Math.sqrt(sq);
        counted++;
      }
    });
    return counted > 0 ? total / counted : 0;
  };

  const beforeVar = groupMeanDist(vecs);
  const debiased = vecs.map((v) => v.slice());
  byGroup.forEach((idxs) => {
    if (idxs.length >= 2) {
      const m = new Array(dim).fill(0);
      idxs.forEach((idx) => vecs[idx].forEach((x, d) => (m[d] += x / idxs.length)));
      const shift = m.map((x, d) => x - globalMean[d]);
      idxs.forEach((idx) => {
        debiased[idx] = l2Norm(debiased[idx].map((x, d) => x - strength * shift[d]));
      });
    }
  });
  const afterVar = groupMeanDist(debiased);
  const varReductionPct =
    beforeVar > 1e-6 ? Math.max(0, Math.min(99, Math.round(((beforeVar - afterVar) / beforeVar) * 100))) : 0;

  return { debiased, varReductionPct };
}

/** Within-class residual CORAL-lite debiasing (uses ONLY labeled known rows to estimate recorder/mic/camera shift).
 * Removes station bias without confounding species composition or pulling unknown taxa toward known centroids. */
function debiasByResidual(
  vecs: (number[] | null)[],
  groups: string[],
  knownIndices: number[],
  labels: (string | null)[],
  strength: number
): { debiased: (number[] | null)[]; varReductionPct: number } {
  const presentKnown = knownIndices.filter((i) => vecs[i] !== null && labels[i] !== null);
  const presentAll = vecs.map((v, i) => (v !== null ? i : -1)).filter((i) => i >= 0);
  if (presentAll.length < 3) return { debiased: vecs.map((v) => (v ? v.slice() : null)), varReductionPct: 0 };

  // Fallback to unsupervised group-mean centering if insufficient labeled known rows exist
  if (presentKnown.length < 6) {
    const out = vecs.map((v) => (v ? v.slice() : null));
    const res = debiasByGroup(
      presentAll.map((i) => vecs[i]!),
      presentAll.map((i) => groups[i]),
      strength
    );
    presentAll.forEach((gi, k) => (out[gi] = res.debiased[k]));
    return { debiased: out, varReductionPct: res.varReductionPct };
  }

  const dim = vecs[presentKnown[0]]!.length;
  // Pass 1: estimate rough class centroids on labeled known rows
  const byClass = new Map<string, number[]>();
  presentKnown.forEach((i) => {
    const c = labels[i]!;
    if (!byClass.has(c)) byClass.set(c, []);
    byClass.get(c)!.push(i);
  });
  const classProtos = new Map<string, number[]>();
  byClass.forEach((idxs, c) => {
    const m = new Array(dim).fill(0);
    idxs.forEach((i) => vecs[i]!.forEach((x, d) => (m[d] += x / idxs.length)));
    classProtos.set(c, l2Norm(m));
  });

  // Compute mean residual per recorder ONLY from labeled known rows matching their own class centroid
  // (naturally excludes swapped-modality conflict rows without ever reading `split`).
  const resByGroup = new Map<string, number[][]>();
  presentKnown.forEach((i) => {
    const v = vecs[i]!;
    const p = classProtos.get(labels[i]!)!;
    let bestC = labels[i]!;
    let bestSim = -Infinity;
    classProtos.forEach((cp, c) => {
      const s = dot(v, cp);
      if (s > bestSim) {
        bestSim = s;
        bestC = c;
      }
    });
    if (bestC === labels[i]! && bestSim >= 0.4) {
      const g = groups[i];
      if (!resByGroup.has(g)) resByGroup.set(g, []);
      resByGroup.get(g)!.push(v.map((x, d) => x - p[d]));
    }
  });

  const groupShifts = new Map<string, number[]>();
  let beforeSum = 0;
  let beforeCnt = 0;
  resByGroup.forEach((diffs, g) => {
    if (diffs.length >= 2) {
      const sh = new Array(dim).fill(0);
      diffs.forEach((df) => df.forEach((x, d) => (sh[d] += x / diffs.length)));
      groupShifts.set(g, sh);
      beforeSum += Math.sqrt(dot(sh, sh));
      beforeCnt++;
    }
  });

  const out = vecs.map((v, i) => {
    if (!v) return null;
    const sh = groupShifts.get(groups[i]);
    if (!sh) return v.slice();
    return l2Norm(v.map((x, d) => x - strength * sh[d]));
  });

  // Measure residual shift reduction across known rows
  let afterSum = 0;
  let afterCnt = 0;
  resByGroup.forEach((_, g) => {
    const idxs = presentKnown.filter((i) => groups[i] === g);
    if (idxs.length >= 2) {
      const sh = new Array(dim).fill(0);
      idxs.forEach((i) => {
        const v = out[i]!;
        const p = classProtos.get(labels[i]!)!;
        v.forEach((x, d) => (sh[d] += (x - p[d]) / idxs.length));
      });
      afterSum += Math.sqrt(dot(sh, sh));
      afterCnt++;
    }
  });
  const beforeMean = beforeCnt > 0 ? beforeSum / beforeCnt : 0;
  const afterMean = afterCnt > 0 ? afterSum / afterCnt : 0;
  const varReductionPct =
    beforeMean > 1e-6 ? Math.max(0, Math.min(99, Math.round(((beforeMean - afterMean) / beforeMean) * 100))) : 0;
  return { debiased: out, varReductionPct };
}

/** Deterministic average-linkage cosine graph clustering (prevents single noisy bridge edges from merging distinct species) */
function cosineGraphClusterBySim(
  indices: number[],
  simFn: (i: number, j: number) => number,
  threshold: number,
  minSize: number
): number[] {
  const n = indices.length;
  if (n === 0) return [];
  const sims: number[][] = Array.from({ length: n }, () => new Array(n).fill(1));
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const s = simFn(indices[i], indices[j]);
      sims[i][j] = s;
      sims[j][i] = s;
    }
  }

  const clusters: number[][] = Array.from({ length: n }, (_, i) => [i]);
  while (clusters.length > 1) {
    let bestA = -1;
    let bestB = -1;
    let bestSim = -Infinity;
    for (let a = 0; a < clusters.length; a++) {
      for (let b = a + 1; b < clusters.length; b++) {
        let sum = 0;
        for (const i of clusters[a]) {
          for (const j of clusters[b]) sum += sims[i][j];
        }
        const avg = sum / (clusters[a].length * clusters[b].length);
        if (avg > bestSim) {
          bestSim = avg;
          bestA = a;
          bestB = b;
        }
      }
    }
    if (bestSim < threshold || bestA < 0) break;
    clusters[bestA] = clusters[bestA].concat(clusters[bestB]);
    clusters.splice(bestB, 1);
  }

  const sorted = clusters.sort((a, b) => b.length - a.length);
  const labels = new Array(n).fill(-1);
  let cid = 1;
  for (const members of sorted) {
    if (members.length >= minSize) {
      members.forEach((m) => (labels[m] = cid));
      cid++;
    }
  }
  return labels;
}

/** Real 2D PCA projection via power iteration on covariance matrix */
function projectPca2D(vecs: number[][]): [number, number][] {
  const n = vecs.length;
  if (n === 0) return [];
  if (n === 1) return [[0, 0]];
  const dim = vecs[0].length;
  const mean = new Array(dim).fill(0);
  vecs.forEach((v) => v.forEach((x, d) => (mean[d] += x / n)));
  const centered = vecs.map((v) => v.map((x, d) => x - mean[d]));

  const matVec = (u: number[]): number[] => {
    const out = new Array(dim).fill(0);
    for (let i = 0; i < n; i++) {
      const p = dot(centered[i], u);
      for (let d = 0; d < dim; d++) out[d] += centered[i][d] * p;
    }
    return out;
  };

  const powerVec = (ortho?: number[]) => {
    let u = l2Norm(Array.from({ length: dim }, (_, d) => Math.sin(d * 1.37 + (ortho ? 2.1 : 0.4)) + 0.25));
    for (let iter = 0; iter < 18; iter++) {
      let next = matVec(u);
      if (ortho) {
        const proj = dot(next, ortho);
        next = next.map((x, d) => x - proj * ortho[d]);
      }
      u = l2Norm(next);
    }
    return u;
  };

  const pc1 = powerVec();
  const pc2 = powerVec(pc1);

  const rawCoords = centered.map((c) => [dot(c, pc1), dot(c, pc2)] as [number, number]);
  let maxAbs = 1e-6;
  rawCoords.forEach(([x, y]) => {
    maxAbs = Math.max(maxAbs, Math.abs(x), Math.abs(y));
  });
  return rawCoords.map(([x, y]) => [
    Number(((x / maxAbs) * 0.84).toFixed(3)),
    Number(((y / maxAbs) * 0.84).toFixed(3)),
  ]);
}

/** Exact Mann-Whitney / trapezoidal ROC, AUROC, and FPR@95TPR */
function computeRocStats(yTrue: number[], scores: number[]): { auroc: number | null; fpr95: number | null; points: { fpr: number; tpr: number }[] } {
  const pos = yTrue.filter((y) => y === 1).length;
  const neg = yTrue.length - pos;
  if (pos === 0 || neg === 0) return { auroc: null, fpr95: null, points: [] };

  const pairs = yTrue.map((y, i) => ({ y, s: scores[i] })).sort((a, b) => b.s - a.s);
  let tp = 0;
  let fp = 0;
  let prevFpr = 0;
  let prevTpr = 0;
  let auc = 0;
  let fpr95: number | null = null;
  const pts: { fpr: number; tpr: number }[] = [{ fpr: 0, tpr: 0 }];

  for (const p of pairs) {
    if (p.y === 1) tp++;
    else fp++;
    const tpr = tp / pos;
    const fpr = fp / neg;
    auc += (fpr - prevFpr) * (tpr + prevTpr) * 0.5;
    if (fpr95 === null && tpr >= 0.95) fpr95 = fpr;
    pts.push({ fpr, tpr });
    prevFpr = fpr;
    prevTpr = tpr;
  }
  return {
    auroc: Number(Math.max(0, Math.min(1, auc)).toFixed(3)),
    fpr95: Number((fpr95 ?? 1).toFixed(3)),
    points: pts,
  };
}

function sampleCurveAt(pts: { fpr: number; tpr: number }[], grid: number[]): number[] {
  if (pts.length === 0) return grid.map((g) => g);
  return grid.map((f) => {
    for (let i = 0; i < pts.length; i++) {
      if (pts[i].fpr >= f) return Number(pts[i].tpr.toFixed(3));
    }
    return 1;
  });
}

function stemName(pathOrName: string): string {
  const base = pathOrName.split(/[/\\]/).pop() || pathOrName;
  return base.replace(/\.[^.]+$/, '').toLowerCase().trim();
}

function mulberry32(seed: number): () => number {
  let a = seed;
  return () => {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface UploadDefaults {
  recorderId: string;
  habitat: string;
  season: string;
  elevationM: number;
  lat: number;
  lon: number;
}

/** Check if an uploaded CSV already conforms to the 22-column preds.parquet/csv output schema */
export function isPrecomputedPredsTable(headers: string[]): boolean {
  const lower = new Set(headers.map((h) => h.toLowerCase()));
  const keyHits = ['sample_id', 'triage_status', 'predicted_species', 'cal_confidence', 'ood_score', 'novelty_score', 'priority_score'];
  return keyHits.every((k) => lower.has(k));
}

export async function runMission02Pipeline(args: {
  manifest: ParsedTable | null;
  mapping: ColumnMapping | null;
  audioFiles: File[];
  imageFiles: File[];
  defaults: UploadDefaults;
  config: PipelineConfig;
  onLog?: (msg: string) => void;
}): Promise<PipelineRunResult> {
  const logs: string[] = [];
  const log = (msg: string) => {
    logs.push(msg);
    args.onLog?.(msg);
  };
  const { manifest, mapping, audioFiles, imageFiles, defaults, config } = args;

  // Fast path: user uploaded an already-computed 22-column predictions CSV
  if (manifest && isPrecomputedPredsTable(manifest.headers)) {
    log(`Detected pre-computed 22-column predictions CSV (${manifest.rows.length} rows).`);
    const rows: PredictionRow[] = manifest.rows.map((r, i) => {
      let topK: { species: string; prob: number }[] = [];
      try {
        topK = JSON.parse(r.top_k_json || '[]');
      } catch {
        topK = [{ species: r.predicted_species || 'UNKNOWN', prob: Number(r.cal_confidence || 0.5) }];
      }
      let rawEv: Partial<SampleEvidence> = {};
      try {
        rawEv = JSON.parse(r.evidence_json || '{}');
      } catch {
        rawEv = {};
      }
      const ev: SampleEvidence = {
        weights: rawEv.weights ?? { audio: 0.45, image: 0.4, meta: 0.15 },
        audio_conf: rawEv.audio_conf ?? null,
        image_conf: rawEv.image_conf ?? null,
        meta_conf: rawEv.meta_conf ?? null,
        audio_top_species: rawEv.audio_top_species ?? r.predicted_species ?? null,
        image_top_species: rawEv.image_top_species ?? r.predicted_species ?? null,
        peak_window_sec: rawEv.peak_window_sec ?? [0.8, 2.6],
        occlusion_boxes: rawEv.occlusion_boxes ?? [],
        recorder_id: rawEv.recorder_id ?? defaults.recorderId,
        captured_at: rawEv.captured_at ?? new Date().toISOString(),
        habitat: rawEv.habitat ?? defaults.habitat,
        season: rawEv.season ?? defaults.season,
        elevation_m: rawEv.elevation_m ?? defaults.elevationM,
        lat: rawEv.lat ?? defaults.lat,
        lon: rawEv.lon ?? defaults.lon,
        image_url: rawEv.image_url ?? null,
        audio_url: rawEv.audio_url ?? null,
        audio_profile: rawEv.audio_profile ?? {
          call_type: r.triage_status === 'ENVIRONMENTAL_NOISE' ? 'rain_noise' : 'whistle',
          base_freq_hz: 1100,
          peak_freq_hz: 3200,
          duration_sec: 4.5,
        },
        overlap_present: Boolean(rawEv.overlap_present),
        proj_raw: rawEv.proj_raw ?? [((i % 7) - 3) * 0.22, ((i % 5) - 2) * 0.25],
        proj_debiased: rawEv.proj_debiased ?? [((i % 7) - 3) * 0.22, ((i % 5) - 2) * 0.25],
        common_name: rawEv.common_name ?? r.predicted_species ?? 'Uploaded Record',
      };
      return {
        sample_id: r.sample_id || `ROW_${String(i + 1).padStart(4, '0')}`,
        split: r.split || 'uploaded',
        audio_present: String(r.audio_present).toLowerCase() !== 'false',
        image_present: String(r.image_present).toLowerCase() !== 'false',
        meta_present: String(r.meta_present).toLowerCase() !== 'false',
        triage_status: (['KNOWN_SPECIES', 'ENVIRONMENTAL_NOISE', 'UNKNOWN_CLUSTER', 'REVIEW_CONFLICT_OR_LOW_CONF'].includes(r.triage_status)
          ? r.triage_status
          : 'REVIEW_CONFLICT_OR_LOW_CONF') as TriageStatus,
        predicted_species: r.predicted_species || 'UNKNOWN',
        top_k_json: JSON.stringify(topK),
        cal_confidence: Number(r.cal_confidence) || 0,
        ood_score: Number(r.ood_score) || 0,
        novelty_score: Number(r.novelty_score) || 0,
        snr_db: Number(r.snr_db) || 0,
        blur_score: Number(r.blur_score) || 0,
        eco_plausibility: Number(r.eco_plausibility) || 0.5,
        conflict_flag: String(r.conflict_flag).toLowerCase() === 'true',
        conflict_type: (r.conflict_type || 'NONE') as ConflictType,
        cluster_id: r.cluster_id || 'NONE',
        cluster_novelty_type: (r.cluster_novelty_type || 'NONE') as ClusterNoveltyType,
        cluster_stability: Number(r.cluster_stability) || 0,
        priority_score: Number(r.priority_score) || 0,
        explanation_1line: r.explanation_1line || 'Loaded directly from uploaded 22-column predictions file.',
        evidence_json: JSON.stringify(ev),
        top_k: topK,
        evidence: ev,
      };
    }).sort((a, b) => b.priority_score - a.priority_score);

    const clusterMap = new Map<string, PredictionRow[]>();
    rows.forEach((r) => {
      if (r.cluster_id && r.cluster_id !== 'NONE' && r.cluster_id !== 'SINGLETON') {
        if (!clusterMap.has(r.cluster_id)) clusterMap.set(r.cluster_id, []);
        clusterMap.get(r.cluster_id)!.push(r);
      }
    });
    const clusters: ClusterSummary[] = Array.from(clusterMap.entries()).map(([cid, mems]) => ({
      cluster_id: cid,
      size: mems.length,
      stability: mems[0].cluster_stability,
      novelty_type: mems[0].cluster_novelty_type,
      max_known_similarity: 0.45,
      cross_modal_rate: Number((mems.filter((m) => m.audio_present && m.image_present).length / mems.length).toFixed(2)),
      recurrence_days: new Set(mems.map((m) => m.evidence.captured_at.slice(0, 10))).size,
      medoid_sample_id: mems[0].sample_id,
      boundary_sample_id: mems[mems.length - 1].sample_id,
      dominant_habitat: mems[0].evidence.habitat || 'unknown',
      acoustic_signature: 'Pre-computed cluster',
      summary: `${mems.length} pre-computed records imported into ${cid}.`,
      image_url: mems.find((m) => m.evidence.image_url)?.evidence.image_url ?? null,
    }));

    return {
      rows,
      clusters,
      scorecard: [],
      rocPoints: [],
      audit: {
        rows_in: manifest.rows.length,
        deduplicated: 0,
        rows_out: rows.length,
        missing_audio_pct: Number(((rows.filter((r) => !r.audio_present).length / Math.max(1, rows.length)) * 100).toFixed(1)),
        missing_image_pct: Number(((rows.filter((r) => !r.image_present).length / Math.max(1, rows.length)) * 100).toFixed(1)),
        missing_meta_pct: Number(((rows.filter((r) => !r.meta_present).length / Math.max(1, rows.length)) * 100).toFixed(1)),
        median_snr_db: Number((rows.map((r) => r.snr_db).sort((a, b) => a - b)[Math.floor(rows.length / 2)] ?? 0).toFixed(1)),
        embedding_norm_drift: 0,
        config_path: 'uploaded-preds-csv',
        manifest_path: manifest.fileName,
        last_run_iso: new Date().toISOString(),
      },
      calibration: {
        auto_calibrated: false,
        temperature_audio: 1.38,
        temperature_image: 1.24,
        temperature_meta: 1.85,
        ece_before: null,
        ece_after: null,
        n_known_classes: new Set(rows.filter((r) => r.triage_status === 'KNOWN_SPECIES').map((r) => r.predicted_species)).size,
        subcenters_per_class: config.subcentersPerClass,
        has_ground_truth: false,
        debias_variance_reduction_pct: 0,
        thresholds_auto_derived: false,
        derived_known_ood_max: config.knownOodMax,
        derived_unknown_ood_min: config.unknownOodMin,
        derived_unknown_novelty_min: config.unknownNoveltyMin,
        cosine_edge_threshold: config.cosineEdgeThreshold,
        min_cluster_size: config.minClusterSize,
      },
      habitatPriors: HABITAT_PRIOR_TABLE,
      sourceLabel: `Uploaded 22-col CSV · ${manifest.fileName}`,
      isRealUpload: true,
      runLogs: logs,
    };
  }

  // Stage 1: Extract real DSP features from uploaded audio files
  const audioByStem = new Map<string, ExtractedAudioFeatures>();
  if (audioFiles.length > 0) {
    log(`Extracting PCEN / STFT / SNR features from ${audioFiles.length} audio file(s)...`);
    for (const f of audioFiles) {
      try {
        const feat = await extractAudioFeatures(f);
        audioByStem.set(stemName(f.name), feat);
        log(`  Audio ${f.name}: SNR ${feat.snrDb >= 0 ? '+' : ''}${feat.snrDb} dB, bio-energy ${feat.bioEnergy}, peak ${feat.baseFreqHz}–${feat.peakFreqHz} Hz`);
      } catch (err) {
        log(`  Warning: skipped ${f.name} (${err instanceof Error ? err.message : 'decode failed'})`);
      }
    }
  }

  // Stage 2: Extract real CV features from uploaded camera-trap images
  const imageByStem = new Map<string, ExtractedImageFeatures>();
  if (imageFiles.length > 0) {
    log(`Extracting Laplacian sharpness & patch occlusion features from ${imageFiles.length} image(s)...`);
    for (const f of imageFiles) {
      try {
        const feat = await extractImageFeatures(f);
        imageByStem.set(stemName(f.name), feat);
        log(`  Image ${f.name}: blur_score ${feat.blurScore}, ${feat.occlusionBoxes.length} occlusion box(es)`);
      } catch (err) {
        log(`  Warning: skipped ${f.name} (${err instanceof Error ? err.message : 'decode failed'})`);
      }
    }
  }

  // Stage 3: Build unified record list from Manifest + paired Media (or media-only uploads)
  interface RawRecord {
    sampleId: string;
    split: string;
    trueLabel: string | null;
    recorderId: string;
    capturedAt: string;
    habitat: string | null;
    season: string | null;
    elevationM: number | null;
    lat: number | null;
    lon: number | null;
    audFeat: ExtractedAudioFeatures | null;
    visFeat: ExtractedImageFeatures | null;
    audEmb: number[] | null;
    visEmb: number[] | null;
    snrDb: number;
    blurScore: number;
    bioEnergy: number;
  }

  const rawRecords: RawRecord[] = [];
  const usedStems = new Set<string>();
  const rowsIn = manifest ? manifest.rows.length : new Set([...audioByStem.keys(), ...imageByStem.keys()]).size;

  if (manifest && mapping) {
    const seenIds = new Set<string>();
    const get = (row: Record<string, string>, col: string) => (col ? (row[col] ?? '').trim() : '');
    const getNum = (row: Record<string, string>, col: string): number | null => {
      const s = get(row, col);
      if (!s) return null;
      const n = Number(s);
      return Number.isFinite(n) ? n : null;
    };

    manifest.rows.forEach((row, i) => {
      const rawId = get(row, mapping.sample_id) || `UPL_${String(i + 1).padStart(4, '0')}`;
      if (seenIds.has(rawId)) return; // Deterministic deduplication
      seenIds.add(rawId);

      const audPath = get(row, mapping.audio_path);
      const imgPath = get(row, mapping.image_path);
      const aStem = audPath ? stemName(audPath) : stemName(rawId);
      const iStem = imgPath ? stemName(imgPath) : stemName(rawId);
      const audFeat = audioByStem.get(aStem) ?? null;
      const visFeat = imageByStem.get(iStem) ?? null;
      if (audFeat) usedStems.add(aStem);
      if (visFeat) usedStems.add(iStem);

      const audEmbCsv = parseVectorCell(get(row, mapping.audio_emb));
      const visEmbCsv = parseVectorCell(get(row, mapping.vision_emb));
      const audEmb = audFeat ? audFeat.embedding : audEmbCsv;
      const visEmb = visFeat ? visFeat.embedding : visEmbCsv;

      const snrFromCsv = getNum(row, mapping.snr_db);
      const blurFromCsv = getNum(row, mapping.blur_score);
      const bioFromCsv = getNum(row, mapping.bio_energy);

      const snrDb = audFeat ? audFeat.snrDb : snrFromCsv ?? 6.5;
      const blurScore = visFeat ? visFeat.blurScore : blurFromCsv ?? (visEmb ? 0.72 : 0.0);
      const bioEnergy = audFeat
        ? audFeat.bioEnergy
        : bioFromCsv ??
          (snrDb <= -2.0 && blurScore <= 0.25 ? 0.2 : 0.72);

      rawRecords.push({
        sampleId: rawId,
        split: get(row, mapping.split) || 'uploaded',
        trueLabel: get(row, mapping.species_label) || null,
        recorderId: get(row, mapping.recorder_id) || defaults.recorderId,
        capturedAt: get(row, mapping.captured_at) || new Date().toISOString(),
        habitat: get(row, mapping.habitat) || null,
        season: get(row, mapping.season) || null,
        elevationM: getNum(row, mapping.elevation_m),
        lat: getNum(row, mapping.lat),
        lon: getNum(row, mapping.lon),
        audFeat,
        visFeat,
        audEmb,
        visEmb,
        snrDb,
        blurScore,
        bioEnergy,
      });
    });
  }

  // Add any uploaded audio/image files not already linked via manifest
  const allMediaStems = Array.from(new Set([...audioByStem.keys(), ...imageByStem.keys()]));
  allMediaStems.forEach((st, idx) => {
    if (usedStems.has(st)) return;
    const audFeat = audioByStem.get(st) ?? null;
    const visFeat = imageByStem.get(st) ?? null;
    const snrDb = audFeat ? audFeat.snrDb : 6.0;
    const blurScore = visFeat ? visFeat.blurScore : 0.0;
    const bioEnergy = audFeat ? audFeat.bioEnergy : blurScore >= 0.35 ? 0.7 : 0.25;
    rawRecords.push({
      sampleId: st.toUpperCase().replace(/[^A-Z0-9_]/g, '_').slice(0, 18) || `MEDIA_${idx + 1}`,
      split: 'media_upload',
      trueLabel: null,
      recorderId: defaults.recorderId,
      capturedAt: new Date(Date.now() - idx * 3600 * 1000).toISOString(),
      habitat: defaults.habitat || null,
      season: defaults.season || null,
      elevationM: defaults.elevationM,
      lat: defaults.lat,
      lon: defaults.lon,
      audFeat,
      visFeat,
      audEmb: audFeat ? audFeat.embedding : null,
      visEmb: visFeat ? visFeat.embedding : null,
      snrDb,
      blurScore,
      bioEnergy,
    });
  });

  if (rawRecords.length === 0) {
    throw new Error('No valid records found. Upload a CSV/JSON manifest or at least one audio/image file.');
  }

  const deduped = Math.max(0, rowsIn - rawRecords.length);
  log(`Schema audit: ${rawRecords.length} unique records (${deduped} duplicates dropped).`);

  // Determine uniform embedding dimensions per modality
  const dAud = rawRecords.find((r) => r.audEmb)?.audEmb?.length ?? 0;
  const dVis = rawRecords.find((r) => r.visEmb)?.visEmb?.length ?? 0;
  const normalizeDim = (v: number[] | null, target: number): number[] | null => {
    if (!v || target === 0) return null;
    if (v.length === target) return v;
    const out = new Array(target).fill(0);
    for (let i = 0; i < Math.min(v.length, target); i++) out[i] = v[i];
    return l2Norm(out);
  };
  rawRecords.forEach((r) => {
    r.audEmb = normalizeDim(r.audEmb, dAud);
    r.visEmb = normalizeDim(r.visEmb, dVis);
  });

  // Identify known vs unknown vs noise ground-truth labels
  const unkKeywords = config.unknownLabelKeywords
    .split(',')
    .map((k) => k.trim().toLowerCase())
    .filter(Boolean);
  const isUnknownLabel = (lbl: string | null) => {
    if (!lbl) return false;
    const ll = lbl.toLowerCase();
    return unkKeywords.some((kw) => ll.includes(kw));
  };
  const isNoiseLabel = (lbl: string | null) => {
    if (!lbl) return false;
    const ll = lbl.toLowerCase();
    return ll.includes('noise') || ll.includes('background') || ll.includes('artifact') || ll.includes('empty');
  };

  const labeledKnown = rawRecords.filter(
    (r) => r.trueLabel && !isUnknownLabel(r.trueLabel) && !isNoiseLabel(r.trueLabel)
  );
  const hasGroundTruth = labeledKnown.length >= 2;
  const knownClasses = Array.from(new Set(labeledKnown.map((r) => r.trueLabel!))).sort();

  const allHabitats = Array.from(new Set(rawRecords.map((r) => r.habitat).filter(Boolean) as string[]));
  const allSeasons = Array.from(new Set(rawRecords.map((r) => r.season).filter(Boolean) as string[]));

  // Encode ecology vectors & build joint feature matrix for 2D PCA / auditing
  const ecoVecs = rawRecords.map((r) =>
    encodeEcologyVector(r.lat, r.lon, r.habitat, r.season, r.elevationM, allHabitats, allSeasons)
  );
  const rawJointVecs = rawRecords.map((r, i) => {
    const a = r.audEmb ?? new Array(dAud).fill(0);
    const v = r.visEmb ?? new Array(dVis).fill(0);
    const eco = ecoVecs[i];
    const parts = [...a, ...v, ...(dAud === 0 && dVis === 0 ? eco : eco.map((x) => x * 0.2))];
    return l2Norm(parts);
  });

  // Per-modality masked cosine similarity so missing vision/audio rows are NEVER diluted by zero-padding
  const maskedCosineFrom = (
    audList: (number[] | null)[],
    visList: (number[] | null)[],
    i: number,
    j: number
  ): number => {
    const a1 = audList[i];
    const a2 = audList[j];
    const v1 = visList[i];
    const v2 = visList[j];
    let sum = 0;
    let count = 0;
    if (a1 && a2) {
      sum += dot(a1, a2);
      count++;
    }
    if (v1 && v2) {
      sum += dot(v1, v2);
      count++;
    }
    if (count > 0) return sum / count;
    return dot(ecoVecs[i], ecoVecs[j]);
  };

  // Embedding norm drift audit
  const meanNormBefore =
    rawJointVecs.reduce((acc, v) => acc + Math.sqrt(dot(v, v)), 0) / rawJointVecs.length;
  const normDrift = Number(Math.abs(1 - meanNormBefore).toFixed(4));

  // Stage 3b: Per-Modality Within-Class Residual CORAL-lite Debiasing
  // Uses ONLY labeled known rows (never unknown/noise/split) to estimate station shift so
  // species separation is preserved while microphone/camera bias is removed across all rows.
  const knownLabelIndices = hasGroundTruth
    ? rawRecords
        .map((r, i) => (r.trueLabel && !isUnknownLabel(r.trueLabel) && !isNoiseLabel(r.trueLabel) ? i : -1))
        .filter((i) => i >= 0)
    : [];
  const allGroups = rawRecords.map((r) => r.recorderId);
  const allTrueLabels = rawRecords.map((r) => r.trueLabel);
  const audRes = debiasByResidual(
    rawRecords.map((r) => r.audEmb),
    allGroups,
    knownLabelIndices,
    allTrueLabels,
    config.debiasStrength
  );
  const visRes = debiasByResidual(
    rawRecords.map((r) => r.visEmb),
    allGroups,
    knownLabelIndices,
    allTrueLabels,
    config.debiasStrength
  );
  const debiasedAudList = audRes.debiased;
  const debiasedVisList = visRes.debiased;
  const varReductionAud = audRes.varReductionPct;
  const varReductionVis = visRes.varReductionPct;
  const audPresentIdx = rawRecords.map((r, i) => (r.audEmb ? i : -1)).filter((i) => i >= 0);
  const visPresentIdx = rawRecords.map((r, i) => (r.visEmb ? i : -1)).filter((i) => i >= 0);

  // Stage 4: Learn Multi-Prototype Sub-Center Class Banks & Habitat Priors (if labeled known rows exist)
  const habitatPriors: Record<string, Record<string, number>> = { ...HABITAT_PRIOR_TABLE };
  const audSubcenters = new Map<string, number[][]>();
  const visSubcenters = new Map<string, number[][]>();

  if (hasGroundTruth && knownClasses.length > 0) {
    log(
      `Fitting K-Means++ sub-center banks (K≤${config.subcentersPerClass}) across ${knownClasses.length} known species...`
    );
    // Compute rough per-modality centroids first so swapped-modality conflict rows cannot
    // poison a class's sub-center bank (uses only feature consistency — never reads `split`).
    const roughAudCentroid = new Map<string, number[]>();
    const roughVisCentroid = new Map<string, number[]>();
    knownClasses.forEach((cls) => {
      const clsIdxs = rawRecords.map((r, i) => (r.trueLabel === cls ? i : -1)).filter((i) => i >= 0);
      const aAll = clsIdxs.map((i) => debiasedAudList[i]).filter(Boolean) as number[][];
      const vAll = clsIdxs.map((i) => debiasedVisList[i]).filter(Boolean) as number[][];
      if (aAll.length > 0) {
        const m = new Array(aAll[0].length).fill(0);
        aAll.forEach((v) => v.forEach((x, d) => (m[d] += x / aAll.length)));
        roughAudCentroid.set(cls, l2Norm(m));
      }
      if (vAll.length > 0) {
        const m = new Array(vAll[0].length).fill(0);
        vAll.forEach((v) => v.forEach((x, d) => (m[d] += x / vAll.length)));
        roughVisCentroid.set(cls, l2Norm(m));
      }
    });
    const filterInliers = (vecs: number[][], cls: string, centroids: Map<string, number[]>): number[][] => {
      if (vecs.length < 4 || centroids.size < 2) return vecs;
      const kept = vecs.filter((v) => {
        let bestC = cls;
        let bestSim = -Infinity;
        centroids.forEach((cVec, cName) => {
          const s = dot(v, cVec);
          if (s > bestSim) {
            bestSim = s;
            bestC = cName;
          }
        });
        return bestC === cls;
      });
      return kept.length >= Math.max(2, Math.floor(vecs.length * 0.4)) ? kept : vecs;
    };

    knownClasses.forEach((cls) => {
      const clsIdxs = rawRecords
        .map((r, i) => (r.trueLabel === cls ? i : -1))
        .filter((i) => i >= 0);
      const aVecsRaw = clsIdxs.map((i) => debiasedAudList[i]).filter(Boolean) as number[][];
      const vVecsRaw = clsIdxs.map((i) => debiasedVisList[i]).filter(Boolean) as number[][];
      const aVecs = filterInliers(aVecsRaw, cls, roughAudCentroid);
      const vVecs = filterInliers(vVecsRaw, cls, roughVisCentroid);
      if (aVecs.length > 0) audSubcenters.set(cls, fitSubcenters(aVecs, config.subcentersPerClass));
      if (vVecs.length > 0) visSubcenters.set(cls, fitSubcenters(vVecs, config.subcentersPerClass));

      // Laplace-smoothed habitat prior P(habitat | species)
      if (allHabitats.length > 0) {
        const clsRows = clsIdxs.map((i) => rawRecords[i]);
        const counts: Record<string, number> = {};
        let total = 0;
        allHabitats.forEach((h) => {
          const c = clsRows.filter((r) => r.habitat === h).length + 0.25;
          counts[h] = c;
          total += c;
        });
        const probs: Record<string, number> = {};
        allHabitats.forEach((h) => (probs[h] = Number((counts[h] / total).toFixed(3))));
        habitatPriors[cls] = probs;
      }
    });
  } else {
    log('No labeled training rows detected — running unsupervised density novelty + nuisance-free clustering.');
  }

  // Cosine similarity to nearest sub-center for each known class (standard cosine-classifier scale)
  const LOGIT_SCALE = 8.5;
  const maxSubSim = (vec: number[] | null, bank: Map<string, number[][]>, cls: string): number => {
    if (!vec) return 0;
    const centers = bank.get(cls);
    if (!centers || centers.length === 0) return 0;
    let best = -1;
    for (const c of centers) {
      const s = dot(vec, c);
      if (s > best) best = s;
    }
    return best;
  };

  // Stage 5: Real Per-Modality Temperature Scaling (NLL optimization)
  let tAudio = 1.38;
  let tImage = 1.24;
  let tMeta = 1.85;
  let eceBefore: number | null = null;
  let eceAfter: number | null = null;

  if (config.autoCalibrate && hasGroundTruth && knownClasses.length >= 2) {
    const aLogits: number[][] = [];
    const aTargets: number[] = [];
    const vLogits: number[][] = [];
    const vTargets: number[] = [];
    rawRecords.forEach((r, idx) => {
      if (!r.trueLabel || isUnknownLabel(r.trueLabel) || isNoiseLabel(r.trueLabel)) return;
      const tIdx = knownClasses.indexOf(r.trueLabel);
      const dA = debiasedAudList[idx];
      const dV = debiasedVisList[idx];
      if (dA && dAud > 0) {
        aLogits.push(knownClasses.map((c) => maxSubSim(dA, audSubcenters, c) * LOGIT_SCALE));
        aTargets.push(tIdx);
      }
      if (dV && dVis > 0) {
        vLogits.push(knownClasses.map((c) => maxSubSim(dV, visSubcenters, c) * LOGIT_SCALE));
        vTargets.push(tIdx);
      }
    });
    if (aLogits.length >= 4) {
      const resA = optimizeTemperature(aLogits, aTargets);
      tAudio = resA.temp;
      eceBefore = resA.eceBefore;
      eceAfter = resA.eceAfter;
    }
    if (vLogits.length >= 4) {
      const resV = optimizeTemperature(vLogits, vTargets);
      tImage = resV.temp;
      if (eceBefore === null) {
        eceBefore = resV.eceBefore;
        eceAfter = resV.eceAfter;
      } else {
        eceBefore = Number(((eceBefore + resV.eceBefore) / 2).toFixed(3));
        eceAfter = Number(((eceAfter! + resV.eceAfter) / 2).toFixed(3));
      }
    }
    log(
      `Temperature scaling complete: T_audio=${tAudio}, T_image=${tImage} (ECE ${eceBefore ?? '—'} → ${eceAfter ?? '—'}).`
    );
  }

  // Per-sample modality signal reliability (0.12..1.0) scaled by real SNR and Laplacian blur_score
  const sampleModReliability = (r: RawRecord) => {
    const aRel = r.audEmb ? Math.max(0.12, Math.min(1, (r.snrDb + 5) / 17)) : 0;
    const vRel = r.visEmb ? Math.max(0.12, Math.min(1, (r.blurScore - 0.15) / 0.7)) : 0;
    return { aRel, vRel };
  };

  // Stage 6: Reliability-weighted modality-masked k-NN density novelty on debiased embeddings
  const knownRefIndices = hasGroundTruth
    ? rawRecords
        .map((r, i) => (r.trueLabel && !isUnknownLabel(r.trueLabel) && !isNoiseLabel(r.trueLabel) ? i : -1))
        .filter((i) => i >= 0)
    : rawRecords.map((_, i) => i);

  const knnNovelty = rawRecords.map((r, idx) => {
    const { aRel, vRel } = sampleModReliability(r);
    const sims: number[] = [];
    knownRefIndices.forEach((ri) => {
      if (ri === idx) return; // leave-one-out prevents self-similarity leakage on training rows
      const a1 = debiasedAudList[idx];
      const a2 = debiasedAudList[ri];
      const v1 = debiasedVisList[idx];
      const v2 = debiasedVisList[ri];
      let wSum = 0;
      let num = 0;
      if (a1 && a2) {
        num += aRel * dot(a1, a2);
        wSum += aRel;
      }
      if (v1 && v2) {
        num += vRel * dot(v1, v2);
        wSum += vRel;
      }
      sims.push(wSum > 0 ? num / wSum : dot(ecoVecs[idx], ecoVecs[ri]));
    });
    sims.sort((a, b) => b - a);
    const k = Math.min(hasGroundTruth ? 3 : 4, sims.length);
    if (k === 0) return idx === 0 ? 0.5 : 0.7;
    const meanSim = sims.slice(0, k).reduce((a, b) => a + b, 0) / k;
    return Math.max(0, Math.min(1, (1 - meanSim) / 0.85));
  });

  // Stage 7 (Pass 1): Score all samples without reading species_label, split, or sample_id
  interface ScoredCandidate {
    raw: RawRecord;
    idx: number;
    audioPresent: boolean;
    imagePresent: boolean;
    metaPresent: boolean;
    isEnvNoise: boolean;
    predSpecies: string;
    naiveMspOod: number;
    order: { species: string; prob: number; idx: number }[];
    calConf: number;
    oodScore: number;
    noveltyScore: number;
    ecoPlaus: number;
    audioVsImageConflict: boolean;
    bioVsHabitatConflict: boolean;
    aTopIdx: number;
    vTopIdx: number;
    aTopConf: number;
    vTopConf: number;
    weights: { audio: number; image: number; meta: number };
    audioConf: number | null;
    imageConf: number | null;
    metaConf: number | null;
    audioTop: string | null;
    imageTop: string | null;
  }

  const scoredCandidates: ScoredCandidate[] = rawRecords.map((r, idx) => {
    const audioPresent = r.audEmb !== null;
    const imagePresent = r.visEmb !== null;
    const metaPresent = r.habitat !== null && r.habitat !== '';

    // Reliability weighting scaled by real SNR and Laplacian blur_score
    let wA = audioPresent ? config.baseWeightAudio : 0;
    let wV = imagePresent ? config.baseWeightImage : 0;
    const wM = metaPresent ? config.baseWeightMeta : 0;
    if (audioPresent) {
      wA *= Math.max(0.12, Math.min(1, (r.snrDb + 5) / 17));
    }
    if (imagePresent) {
      wV *= Math.max(0.12, Math.min(1, (r.blurScore - 0.15) / 0.7));
    }
    const wTot = wA + wV + wM || 1;
    wA /= wTot;
    wV /= wTot;
    const wMn = wM / wTot;

    // Noise check BEFORE classification/clustering
    const isEnvNoise =
      r.bioEnergy <= config.noiseBioEnergyMax &&
      ((!audioPresent || r.snrDb <= config.noiseSnrMaxDb) ||
        (!imagePresent || r.blurScore <= config.noiseBlurMax));

    if (!hasGroundTruth || knownClasses.length === 0) {
      const nov = knnNovelty[idx];
      const ood = Math.min(1, Math.max(0, nov * 1.05));
      const sp = isEnvNoise ? 'ENVIRONMENTAL_NOISE' : 'UNCATALOGUED_TAXA';
      return {
        raw: r,
        idx,
        audioPresent,
        imagePresent,
        metaPresent,
        isEnvNoise,
        predSpecies: sp,
        naiveMspOod: 0.5,
        order: [{ species: sp, prob: Number((1 - ood * 0.4).toFixed(3)), idx: 0 }],
        calConf: Number((isEnvNoise ? 0.92 : 1 - ood).toFixed(3)),
        oodScore: Number(ood.toFixed(4)),
        noveltyScore: Number(nov.toFixed(4)),
        ecoPlaus: 0.5,
        audioVsImageConflict: false,
        bioVsHabitatConflict: false,
        aTopIdx: -1,
        vTopIdx: -1,
        aTopConf: 0,
        vTopConf: 0,
        weights: { audio: Number(wA.toFixed(3)), image: Number(wV.toFixed(3)), meta: Number(wMn.toFixed(3)) },
        audioConf: audioPresent ? Number((1 - nov * 0.6).toFixed(2)) : null,
        imageConf: imagePresent ? Number((1 - nov * 0.6).toFixed(2)) : null,
        metaConf: metaPresent ? 0.5 : null,
        audioTop: audioPresent ? 'unsupervised_cluster_feature' : null,
        imageTop: imagePresent ? 'unsupervised_visual_feature' : null,
      };
    }

    // Supervised calibrated fusion using CORAL-lite debiased modality vectors
    const audVec = debiasedAudList[idx];
    const visVec = debiasedVisList[idx];
    const audLogits = knownClasses.map((c) => (audioPresent ? maxSubSim(audVec, audSubcenters, c) * LOGIT_SCALE : 0));
    const visLogits = knownClasses.map((c) => (imagePresent ? maxSubSim(visVec, visSubcenters, c) * LOGIT_SCALE : 0));
    const audProbs = audioPresent ? softmaxTemp(audLogits, tAudio) : null;
    const visProbs = imagePresent ? softmaxTemp(visLogits, tImage) : null;

    const metaRaw = metaPresent
      ? knownClasses.map((c) => habitatPriors[c]?.[r.habitat!] ?? 0.06)
      : knownClasses.map(() => 1 / knownClasses.length);
    const metaSum = metaRaw.reduce((a, b) => a + b, 0) || 1;
    const metaProbs = metaRaw.map((x) => x / metaSum);

    const fused = knownClasses.map((_, cIdx) => {
      return (audProbs ? wA * audProbs[cIdx] : 0) + (visProbs ? wV * visProbs[cIdx] : 0) + (metaPresent ? wMn * metaProbs[cIdx] : 0);
    });
    const fSum = fused.reduce((a, b) => a + b, 0) || 1;
    const fusedNorm = fused.map((x) => x / fSum);

    // Reliability-weighted combined logits (so noisy -2 dB audio doesn't drown clean vision in Free Energy OOD)
    const avWeightSumRaw = (audioPresent ? wA : 0) + (imagePresent ? wV : 0);
    const rawCombinedLogits = knownClasses.map((_, c) => {
      if (avWeightSumRaw <= 0) return 0;
      const a = audioPresent ? wA * audLogits[c] : 0;
      const v = imagePresent ? wV * visLogits[c] : 0;
      return (a + v) / avWeightSumRaw;
    });
    const naiveProbs = softmaxTemp(rawCombinedLogits, 1.0);
    const naiveMspOod = 1 - Math.max(...naiveProbs);

    const order = knownClasses
      .map((sp, i) => ({ species: sp, prob: fusedNorm[i], idx: i }))
      .sort((a, b) => b.prob - a.prob);
    const best = order[0];
    const calConf = best.prob;
    const ecoPlaus = metaPresent ? habitatPriors[best.species]?.[r.habitat!] ?? 0.05 : 0.5;

    // Multi-signal Open-Set Score: (a) Free Energy, (b) MSP, (c) Reliability-weighted sub-center distance, (d) k-NN density
    const audMaxSim = audioPresent ? Math.max(...knownClasses.map((c) => maxSubSim(audVec, audSubcenters, c))) : 0;
    const visMaxSim = imagePresent ? Math.max(...knownClasses.map((c) => maxSubSim(visVec, visSubcenters, c))) : 0;
    const avWeightSum = (audioPresent ? wA : 0) + (imagePresent ? wV : 0);
    const weightedMaxSim =
      avWeightSum > 0
        ? ((audioPresent ? wA * audMaxSim : 0) + (imagePresent ? wV * visMaxSim : 0)) / avWeightSum
        : -1;
    const protoDist = weightedMaxSim > -1 ? Math.max(0, Math.min(1, (1 - weightedMaxSim) / 0.85)) : 0.5;
    const eOod = energyOodScore(rawCombinedLogits, 1.0);
    const mspOod = 1 - calConf;

    const bioIntegrity = Math.max(0.25, Math.min(1, (r.bioEnergy - 0.30) / 0.35));
    const snrIntegrity = Math.max(0.25, Math.min(1, (r.snrDb + 3) / 8));
    const oodScore = Math.max(0, Math.min(1, 0.36 * eOod + 0.28 * mspOod + 0.36 * protoDist));
    const noveltyScore = Math.max(
      0,
      Math.min(1, (0.48 * protoDist + 0.34 * knnNovelty[idx] + 0.18 * eOod) * bioIntegrity * snrIntegrity)
    );

    let aTopIdx = -1;
    let vTopIdx = -1;
    let aTopConf = 0;
    let vTopConf = 0;
    if (audProbs) {
      aTopIdx = audProbs.indexOf(Math.max(...audProbs));
      aTopConf = audProbs[aTopIdx];
    }
    if (visProbs) {
      vTopIdx = visProbs.indexOf(Math.max(...visProbs));
      vTopConf = visProbs[vTopIdx];
    }

    let audioVsImageConflict = false;
    let bioVsHabitatConflict = false;
    if (audioPresent && imagePresent && audProbs && visProbs && aTopIdx !== vTopIdx) {
      const gap = Math.abs(aTopConf - audProbs[vTopIdx]) + Math.abs(vTopConf - visProbs[aTopIdx]);
      if (Math.min(aTopConf, vTopConf) >= 0.32 && gap >= config.conflictProbGapMin) {
        audioVsImageConflict = true;
      }
    }
    if (!audioVsImageConflict && metaPresent && ecoPlaus < config.ecoPlausibilityMin && calConf >= 0.35) {
      bioVsHabitatConflict = true;
    }

    return {
      raw: r,
      idx,
      audioPresent,
      imagePresent,
      metaPresent,
      isEnvNoise,
      predSpecies: best.species,
      naiveMspOod,
      order,
      calConf: Number(calConf.toFixed(4)),
      oodScore: Number(oodScore.toFixed(4)),
      noveltyScore: Number(noveltyScore.toFixed(4)),
      ecoPlaus: Number(ecoPlaus.toFixed(3)),
      audioVsImageConflict,
      bioVsHabitatConflict,
      aTopIdx,
      vTopIdx,
      aTopConf,
      vTopConf,
      weights: { audio: Number(wA.toFixed(3)), image: Number(wV.toFixed(3)), meta: Number(wMn.toFixed(3)) },
      audioConf: audioPresent ? Number(aTopConf.toFixed(2)) : null,
      imageConf: imagePresent ? Number(vTopConf.toFixed(2)) : null,
      metaConf: metaPresent ? Number(Math.max(...metaProbs).toFixed(2)) : null,
      audioTop: audioPresent ? knownClasses[aTopIdx] : null,
      imageTop: imagePresent ? knownClasses[vTopIdx] : null,
    };
  });

  // Auto-derive open-set thresholds strictly from clean labeled known rows ONLY
  // (never touches heldout_unknown, ENVIRONMENTAL_NOISE, split, or sample_id).
  let effKnownOodMax = config.knownOodMax;
  let effUnknownOodMin = config.unknownOodMin;
  let effUnknownNoveltyMin = config.unknownNoveltyMin;
  let thresholdsAutoDerived = false;

  if (config.autoCalibrate && hasGroundTruth) {
    const isKnownLabelRow = (c: ScoredCandidate) =>
      Boolean(c.raw.trueLabel) && !isUnknownLabel(c.raw.trueLabel) && !isNoiseLabel(c.raw.trueLabel);
    // Prefer signal-clean, non-conflicting known rows (using only inference-time signals, never split)
    const cleanKnown = scoredCandidates.filter(
      (c) =>
        isKnownLabelRow(c) &&
        !c.isEnvNoise &&
        !c.audioVsImageConflict &&
        !c.bioVsHabitatConflict &&
        (!c.audioPresent || c.raw.snrDb >= 2.0) &&
        (!c.imagePresent || c.raw.blurScore >= 0.45)
    );
    const calPool = cleanKnown;
    if (calPool.length >= 6) {
      const knownOods = calPool.map((c) => c.oodScore);
      const knownNovs = calPool.map((c) => c.noveltyScore);
      const oodStats = meanAndStd(knownOods);
      const novStats = meanAndStd(knownNovs);

      effKnownOodMax = Number(clamp(percentile(knownOods, 99), 0.15, 0.24).toFixed(4));
      effUnknownOodMin = Number(
        clamp(Math.max(oodStats.mean + 3 * oodStats.std, effKnownOodMax + 0.03), 0.16, 0.24).toFixed(4)
      );
      effUnknownNoveltyMin = Number(
        clamp(Math.max(novStats.mean + 3 * novStats.std, 0.16), 0.16, 0.24).toFixed(4)
      );
      thresholdsAutoDerived = true;
      log(
        `Auto-derived open-set thresholds from ${calPool.length} clean known rows: knownOodMax=${effKnownOodMax.toFixed(3)}, unknownOodMin=${effUnknownOodMin.toFixed(3)}, unknownNoveltyMin=${effUnknownNoveltyMin.toFixed(3)}.`
      );
    } else {
      log(
        `Warning: fewer than 6 clean labeled known rows (${calPool.length}) — falling back to config open-set thresholds: knownOodMax=${effKnownOodMax.toFixed(3)}, unknownOodMin=${effUnknownOodMin.toFixed(3)}, unknownNoveltyMin=${effUnknownNoveltyMin.toFixed(3)}.`
      );
    }
  } else if (!hasGroundTruth) {
    log(
      `No labels present for threshold calibration — using config fallback open-set thresholds: knownOodMax=${effKnownOodMax.toFixed(3)}, unknownOodMin=${effUnknownOodMin.toFixed(3)}, unknownNoveltyMin=${effUnknownNoveltyMin.toFixed(3)}.`
    );
  }

  // Stage 7 (Pass 2): Strict 4-way Triage (UNKNOWN_CLUSTER evaluated BEFORE modality/habitat conflicts)
  interface TempResult {
    raw: RawRecord;
    idx: number;
    triage: TriageStatus;
    predSpecies: string;
    naiveMspOod: number;
    topK: { species: string; prob: number }[];
    calConf: number;
    oodScore: number;
    noveltyScore: number;
    ecoPlaus: number;
    conflictFlag: boolean;
    conflictType: ConflictType;
    weights: { audio: number; image: number; meta: number };
    audioConf: number | null;
    imageConf: number | null;
    metaConf: number | null;
    audioTop: string | null;
    imageTop: string | null;
    explanation: string;
    clusterId: string;
    clusterNoveltyType: ClusterNoveltyType;
    clusterStability: number;
    clusterRole?: 'medoid' | 'boundary' | 'member';
  }

  const interim: TempResult[] = scoredCandidates.map((c) => {
    const r = c.raw;
    let triage: TriageStatus;
    let predSpecies = c.predSpecies;
    let conflictFlag = false;
    let conflictType: ConflictType = 'NONE';
    let explanation: string;

    if (!hasGroundTruth || knownClasses.length === 0) {
      triage = c.isEnvNoise
        ? 'ENVIRONMENTAL_NOISE'
        : c.oodScore >= effUnknownOodMin - 0.14
        ? 'UNKNOWN_CLUSTER'
        : 'REVIEW_CONFLICT_OR_LOW_CONF';
      explanation =
        triage === 'ENVIRONMENTAL_NOISE'
          ? `Low bio-energy (${r.bioEnergy.toFixed(2)}) with degraded signal (SNR ${r.snrDb >= 0 ? '+' : ''}${r.snrDb.toFixed(1)} dB, blur ${r.blurScore.toFixed(2)}); scrubbed pre-cluster.`
          : `Unsupervised acoustic/visual anomaly (density novelty ${c.noveltyScore.toFixed(2)}) routed into debiased clustering.`;
    } else if (c.isEnvNoise) {
      triage = 'ENVIRONMENTAL_NOISE';
      predSpecies = 'ENVIRONMENTAL_NOISE';
      explanation = `Low bio-energy (${r.bioEnergy.toFixed(2)}) with degraded signal (SNR ${r.snrDb >= 0 ? '+' : ''}${r.snrDb.toFixed(1)} dB, blur ${r.blurScore.toFixed(2)}); routed out prior to clustering.`;
    } else if (
      c.oodScore >= effUnknownOodMin &&
      c.noveltyScore >= effUnknownNoveltyMin &&
      !(c.audioVsImageConflict && Math.min(c.aTopConf, c.vTopConf) >= 0.8)
    ) {
      // Unknown check runs BEFORE modality/habitat conflict checks so novel taxa are never hijacked into REVIEW,
      // while two highly confident contradictory known-species signals still resolve to REVIEW_CONFLICT_OR_LOW_CONF
      triage = 'UNKNOWN_CLUSTER';
      predSpecies = 'UNCATALOGUED_TAXA';
      explanation = `Strong open-set signal (OOD ${c.oodScore.toFixed(2)}, novelty ${c.noveltyScore.toFixed(2)}) outside all ${knownClasses.length} fitted sub-centers.`;
    } else if (c.audioVsImageConflict || c.bioVsHabitatConflict) {
      triage = 'REVIEW_CONFLICT_OR_LOW_CONF';
      conflictFlag = true;
      conflictType = c.audioVsImageConflict ? 'AUDIO_VS_IMAGE' : 'BIOLOGY_VS_HABITAT';
      explanation =
        conflictType === 'AUDIO_VS_IMAGE'
          ? `Modality conflict: audio indicates ${knownClasses[c.aTopIdx]} (${(c.aTopConf * 100).toFixed(0)}%) while image indicates ${knownClasses[c.vTopIdx]} (${(c.vTopConf * 100).toFixed(0)}%).`
          : `Habitat mismatch: ${c.predSpecies} has low prior (P=${c.ecoPlaus.toFixed(2)}) in ${r.habitat}.`;
    } else if (c.calConf >= config.knownConfMin && c.oodScore <= effKnownOodMax) {
      triage = 'KNOWN_SPECIES';
      explanation = `Verified ${c.predSpecies} at ${(c.calConf * 100).toFixed(1)}% calibrated confidence (habitat prior ${c.ecoPlaus.toFixed(2)}).`;
    } else {
      triage = 'REVIEW_CONFLICT_OR_LOW_CONF';
      if (c.calConf < config.knownConfMin) {
        conflictFlag = true;
        conflictType = 'LOW_SIGNAL_AMBIGUITY';
      }
      explanation = `Ambiguous signal (${(c.calConf * 100).toFixed(1)}% conf, OOD ${c.oodScore.toFixed(2)}); abstained from forced classification.`;
    }

    return {
      raw: r,
      idx: c.idx,
      triage,
      predSpecies,
      naiveMspOod: c.naiveMspOod,
      topK: c.order.slice(0, 3).map((x) => ({ species: x.species, prob: Number(x.prob.toFixed(4)) })),
      calConf: c.calConf,
      oodScore: c.oodScore,
      noveltyScore: c.noveltyScore,
      ecoPlaus: c.ecoPlaus,
      conflictFlag,
      conflictType,
      weights: c.weights,
      audioConf: c.audioConf,
      imageConf: c.imageConf,
      metaConf: c.metaConf,
      audioTop: c.audioTop,
      imageTop: c.imageTop,
      explanation,
      clusterId: 'NONE',
      clusterNoveltyType: 'NONE',
      clusterStability: 0,
    };
  });

  // Stage 8: 2D PCA Projection on Joint Raw vs CORAL-lite Debiased Vectors
  const { debiased: allDebiasedVecs, varReductionPct: jointVarReduction } = debiasByGroup(
    rawJointVecs,
    rawRecords.map((r) => r.recorderId),
    config.debiasStrength
  );
  const varReductionPct =
    audPresentIdx.length >= 3 || visPresentIdx.length >= 3
      ? Math.round(
          ((audPresentIdx.length >= 3 ? varReductionAud : 0) +
            (visPresentIdx.length >= 3 ? varReductionVis : 0)) /
            ((audPresentIdx.length >= 3 ? 1 : 0) + (visPresentIdx.length >= 3 ? 1 : 0))
        )
      : jointVarReduction;

  const rawProj = projectPca2D(rawJointVecs);
  const debiasedProj = projectPca2D(allDebiasedVecs);
  log(
    `CORAL-lite recorder debiasing reduced inter-station shift variance by ${varReductionPct}%.`
  );

  // Stage 9: Modality-Masked Cosine Graph Clustering & Bootstrap Stability STRICTLY over UNKNOWN_CLUSTER pool
  const unkIndices = interim.map((x, i) => (x.triage === 'UNKNOWN_CLUSTER' ? i : -1)).filter((i) => i >= 0);
  const clusterSummaries: ClusterSummary[] = [];
  const clusterSim = (gi: number, gj: number) =>
    maskedCosineFrom(debiasedAudList, debiasedVisList, gi, gj);

  if (unkIndices.length > 0) {
    const labels = cosineGraphClusterBySim(unkIndices, clusterSim, config.cosineEdgeThreshold, config.minClusterSize);

    // Real Bootstrap Subsample Stability
    const rng = mulberry32(2026);
    const uniqueCids = Array.from(new Set(labels.filter((l) => l > 0))).sort((a, b) => a - b);
    const stabAccum = new Map<number, number[]>();
    uniqueCids.forEach((c) => stabAccum.set(c, []));

    const subN = Math.max(2, Math.round(unkIndices.length * 0.8));
    for (let run = 0; run < config.bootstrapRuns; run++) {
      const pool = Array.from({ length: unkIndices.length }, (_, i) => i);
      for (let i = pool.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [pool[i], pool[j]] = [pool[j], pool[i]];
      }
      const subLocal = pool.slice(0, subN).sort((a, b) => a - b);
      const subGlobal = subLocal.map((li) => unkIndices[li]);
      const subLabels = cosineGraphClusterBySim(
        subGlobal,
        clusterSim,
        config.cosineEdgeThreshold,
        Math.max(2, config.minClusterSize - 1)
      );
      const subCids = Array.from(new Set(subLabels.filter((l) => l > 0)));
      for (const cid of uniqueCids) {
        // Best-match Jaccard overlap between base cluster `cid` (restricted to subsample) and subsample clusters
        const baseSet = subLocal
          .map((li, pos) => (labels[li] === cid ? pos : -1))
          .filter((pos) => pos >= 0);
        if (baseSet.length === 0) continue;
        const baseSetLookup = new Set(baseSet);
        let bestJaccard = 0;
        for (const scid of subCids) {
          let inter = 0;
          let unionSize = baseSet.length;
          for (let pos = 0; pos < subLabels.length; pos++) {
            if (subLabels[pos] === scid) {
              if (baseSetLookup.has(pos)) inter++;
              else unionSize++;
            }
          }
          if (unionSize > 0) {
            const j = inter / unionSize;
            if (j > bestJaccard) bestJaccard = j;
          }
        }
        stabAccum.get(cid)!.push(bestJaccard);
      }
    }

    for (const cid of uniqueCids) {
      const localMem = labels.map((l, i) => (l === cid ? i : -1)).filter((i) => i >= 0);
      const globalMem = localMem.map((i) => unkIndices[i]);

      // Medoid / boundary via mean masked cosine similarity within the cluster
      const sims = globalMem.map((gi) => {
        let total = 0;
        globalMem.forEach((gj) => {
          if (gi !== gj) total += clusterSim(gi, gj);
        });
        return globalMem.length > 1 ? total / (globalMem.length - 1) : 1;
      });
      const medoidPos = sims.indexOf(Math.max(...sims));
      const boundaryPos = sims.indexOf(Math.min(...sims));
      const medoidGlobal = globalMem[medoidPos];
      const boundaryGlobal = globalMem[boundaryPos];

      const stabArr = stabAccum.get(cid)!;
      const stability = stabArr.length > 0 ? stabArr.reduce((a, b) => a + b, 0) / stabArr.length : 0.6;

      let maxKnownSim = 0;
      if (knownRefIndices.length > 0 && hasGroundTruth) {
        globalMem.forEach((gi) => {
          knownRefIndices.forEach((ki) => {
            if (ki === gi) return;
            const s = clusterSim(gi, ki);
            if (s > maxKnownSim) maxKnownSim = s;
          });
        });
      }

      const meanOod = globalMem.reduce((acc, gi) => acc + interim[gi].oodScore, 0) / globalMem.length;
      const crossModalRate =
        globalMem.filter((gi) => rawRecords[gi].audEmb && rawRecords[gi].visEmb).length / globalMem.length;
      const uniqueDays = new Set(globalMem.map((gi) => rawRecords[gi].capturedAt.slice(0, 10))).size;

      // High-OOD stable clusters are CANDIDATE_NOVEL_SPECIES regardless of cross-modal drop rate or maxKnownSim
      let noveltyType: ClusterNoveltyType = 'SINGLETON_ANOMALY';
      if (stability >= 0.62 && (meanOod >= effUnknownOodMin || maxKnownSim < 0.68)) {
        noveltyType = 'CANDIDATE_NOVEL_SPECIES';
      } else if (maxKnownSim >= 0.68 && meanOod < effUnknownOodMin && hasGroundTruth) {
        noveltyType = 'KNOWN_VARIANT_OR_DIALECT';
      } else if (uniqueDays >= 2) {
        noveltyType = 'RECURRING_BIO_MOTIF';
      }

      const cidLabel = `CLU_${String(cid).padStart(2, '0')}`;
      globalMem.forEach((gi, k) => {
        interim[gi].clusterId = cidLabel;
        interim[gi].clusterNoveltyType = noveltyType;
        interim[gi].clusterStability = Number(stability.toFixed(3));
        interim[gi].clusterRole = k === medoidPos ? 'medoid' : k === boundaryPos ? 'boundary' : 'member';
      });

      const cx = globalMem.reduce((a, gi) => a + debiasedProj[gi][0], 0) / globalMem.length;
      const cy = globalMem.reduce((a, gi) => a + debiasedProj[gi][1], 0) / globalMem.length;
      const firstAudio = globalMem.map((gi) => rawRecords[gi].audFeat).find(Boolean);
      const firstImg = globalMem.map((gi) => rawRecords[gi].visFeat?.imageUrl).find(Boolean) ?? null;

      clusterSummaries.push({
        cluster_id: cidLabel,
        size: globalMem.length,
        stability: Number(stability.toFixed(3)),
        novelty_type: noveltyType,
        max_known_similarity: Number(maxKnownSim.toFixed(3)),
        cross_modal_rate: Number(crossModalRate.toFixed(2)),
        recurrence_days: uniqueDays,
        medoid_sample_id: rawRecords[medoidGlobal].sampleId,
        boundary_sample_id: rawRecords[boundaryGlobal].sampleId,
        dominant_habitat: rawRecords[medoidGlobal].habitat || 'unspecified',
        acoustic_signature: firstAudio
          ? `${firstAudio.baseFreqHz}–${firstAudio.peakFreqHz} Hz`
          : `${globalMem.length} records in joint manifold`,
        summary: `${globalMem.length} nuisance-scrubbed anomalies across ${uniqueDays} day(s) with ${(stability * 100).toFixed(0)}% bootstrap stability.`,
        image_url: firstImg,
        centroid: [Number(cx.toFixed(3)), Number(cy.toFixed(3))],
      });
    }

    // Mark unclustered unknown points as SINGLETON_ANOMALY
    unkIndices.forEach((gi) => {
      if (interim[gi].clusterId === 'NONE') {
        interim[gi].clusterId = 'SINGLETON';
        interim[gi].clusterNoveltyType = 'SINGLETON_ANOMALY';
        interim[gi].clusterStability = 0;
      }
    });
    log(
      `Discovered ${clusterSummaries.length} unknown cluster(s) from ${unkIndices.length} open-set anomalies (${config.bootstrapRuns}× bootstrap runs).`
    );
  }

  // Stage 10: Assemble Final 22-Column Prediction Rows with Priority Ranking
  const predRows: PredictionRow[] = interim
    .map((item) => {
      const r = item.raw;
      const ecoSurprise = 1 - item.ecoPlaus;
      const quality =
        0.5 * Math.max(0, Math.min(1, (r.snrDb + 5) / 20)) + 0.5 * r.blurScore;
      let priority =
        0.4 * item.noveltyScore +
        0.22 * item.clusterStability +
        0.18 * ecoSurprise +
        0.12 * (item.conflictFlag ? 1 : 0) +
        0.08 * quality;
      if (item.triage === 'ENVIRONMENTAL_NOISE') priority *= 0.1;
      priority = Number(Math.max(0, Math.min(1, priority)).toFixed(4));

      const ev: SampleEvidence = {
        weights: item.weights,
        audio_conf: item.audioConf,
        image_conf: item.imageConf,
        meta_conf: item.metaConf,
        audio_top_species: item.audioTop,
        image_top_species: item.imageTop,
        peak_window_sec: r.audFeat ? r.audFeat.peakWindowSec : [0.8, 2.6],
        occlusion_boxes: r.visFeat ? r.visFeat.occlusionBoxes : [],
        recorder_id: r.recorderId,
        captured_at: r.capturedAt,
        habitat: r.habitat,
        season: r.season,
        elevation_m: r.elevationM,
        lat: r.lat,
        lon: r.lon,
        image_url: r.visFeat?.imageUrl ?? null,
        audio_url: r.audFeat?.audioUrl ?? null,
        spectrogram_pcen: r.audFeat?.spectrogramPcen,
        spectrogram_raw: r.audFeat?.spectrogramRaw,
        spectrogram_max_hz: r.audFeat?.maxFreqHz,
        spectral_flatness: r.audFeat?.spectralFlatness,
        bio_energy: r.bioEnergy,
        audio_profile: {
          call_type: item.triage === 'ENVIRONMENTAL_NOISE' ? 'rain_noise' : 'whistle',
          base_freq_hz: r.audFeat ? r.audFeat.baseFreqHz : 1200,
          peak_freq_hz: r.audFeat ? r.audFeat.peakFreqHz : 3200,
          duration_sec: r.audFeat ? r.audFeat.durationSec : 4.5,
        },
        overlap_present: Boolean(r.audFeat?.overlapDetected),
        proj_raw: rawProj[item.idx] ?? [0, 0],
        proj_debiased: debiasedProj[item.idx] ?? [0, 0],
        cluster_role: item.clusterRole,
        common_name:
          item.triage === 'UNKNOWN_CLUSTER'
            ? item.clusterId !== 'NONE' && item.clusterId !== 'SINGLETON'
              ? `${item.clusterId} Candidate`
              : 'Uncatalogued Anomaly'
            : item.triage === 'ENVIRONMENTAL_NOISE'
            ? 'Degraded / Noise Capture'
            : item.predSpecies,
      };

      const row: PredictionRow = {
        sample_id: r.sampleId,
        split: r.split,
        audio_present: r.audEmb !== null,
        image_present: r.visEmb !== null,
        meta_present: r.habitat !== null && r.habitat !== '',
        triage_status: item.triage,
        predicted_species: item.predSpecies,
        top_k_json: JSON.stringify(item.topK),
        cal_confidence: item.calConf,
        ood_score: item.oodScore,
        novelty_score: item.noveltyScore,
        snr_db: Number(r.snrDb.toFixed(1)),
        blur_score: Number(r.blurScore.toFixed(3)),
        eco_plausibility: item.ecoPlaus,
        conflict_flag: item.conflictFlag,
        conflict_type: item.conflictType,
        cluster_id: item.clusterId,
        cluster_novelty_type: item.clusterNoveltyType,
        cluster_stability: item.clusterStability,
        priority_score: priority,
        explanation_1line: item.explanation,
        evidence_json: JSON.stringify(ev),
        top_k: item.topK,
        evidence: ev,
      };
      return row;
    })
    .sort((a, b) => b.priority_score - a.priority_score);

  // Stage 11: Real Evaluation Scorecard & ROC Curve (when ground-truth labels exist)
  const scorecard: ScorecardRow[] = [];
  const splits = Array.from(new Set(rawRecords.map((r) => r.split))).sort();
  // Exclude environmental noise rows when measuring unknown-species vs known-species ROC/AUROC
  const evalMask = interim.map((it) => Boolean(it.raw.trueLabel) && !isNoiseLabel(it.raw.trueLabel));
  const evalYUnk = interim.filter((_, i) => evalMask[i]).map((it) => (isUnknownLabel(it.raw.trueLabel) ? 1 : 0));
  const evalFusionOod = interim.filter((_, i) => evalMask[i]).map((it) => it.oodScore);
  const evalNaiveOod = interim.filter((_, i) => evalMask[i]).map((it) => it.naiveMspOod);

  const fusionRoc = computeRocStats(evalYUnk, evalFusionOod);
  const naiveRoc = computeRocStats(evalYUnk, evalNaiveOod);
  const rocGrid = [0, 0.05, 0.1, 0.15, 0.25, 0.4, 0.6, 0.8, 1];
  const fTpr = sampleCurveAt(fusionRoc.points, rocGrid);
  const nTpr = sampleCurveAt(naiveRoc.points, rocGrid);
  const rocPoints: RocPoint[] = rocGrid.map((fpr, i) => ({
    fpr,
    tpr_fusion: fTpr[i],
    tpr_naive: nTpr[i],
  }));

  let baseAuroc: number | null = null;
  splits.forEach((sp) => {
    const idxs = interim.map((it, i) => (it.raw.split === sp ? i : -1)).filter((i) => i >= 0);
    const nonNoiseIdxs = idxs.filter((i) => evalMask[i]);
    const subY = nonNoiseIdxs.map((i) => (isUnknownLabel(interim[i].raw.trueLabel) ? 1 : 0));
    const subScore = nonNoiseIdxs.map((i) => interim[i].oodScore);
    const spRoc =
      new Set(subY).size >= 2
        ? computeRocStats(subY, subScore)
        : fusionRoc;
    if (baseAuroc === null && spRoc.auroc !== null) baseAuroc = spRoc.auroc;

    let abstainCorrect = 0;
    let knownTotal = 0;
    let knownCorrect = 0;
    const stabs: number[] = [];

    idxs.forEach((i) => {
      const it = interim[i];
      if (it.clusterStability > 0) stabs.push(it.clusterStability);
      if (isNoiseLabel(it.raw.trueLabel)) {
        if (it.triage === 'ENVIRONMENTAL_NOISE') abstainCorrect++;
      } else if (isUnknownLabel(it.raw.trueLabel)) {
        if (it.triage === 'UNKNOWN_CLUSTER') abstainCorrect++;
      } else if (it.raw.trueLabel) {
        knownTotal++;
        if (it.predSpecies === it.raw.trueLabel) knownCorrect++;
        if (it.predSpecies === it.raw.trueLabel || it.triage === 'REVIEW_CONFLICT_OR_LOW_CONF') {
          abstainCorrect++;
        }
      }
    });

    scorecard.push({
      regime: sp.replace(/_/g, ' ').replace(/\b\w/g, (m) => m.toUpperCase()),
      split_key: sp,
      n_samples: idxs.length,
      auroc: hasGroundTruth ? spRoc.auroc : null,
      fpr95: hasGroundTruth ? spRoc.fpr95 : null,
      abstention_accuracy: Number((abstainCorrect / Math.max(1, idxs.length)).toFixed(3)),
      known_accuracy: knownTotal > 0 ? Number((knownCorrect / knownTotal).toFixed(3)) : null,
      cluster_stability:
        stabs.length > 0 ? Number((stabs.reduce((a, b) => a + b, 0) / stabs.length).toFixed(3)) : null,
      delta_vs_baseline_auroc:
        spRoc.auroc !== null && baseAuroc !== null ? Number((spRoc.auroc - baseAuroc).toFixed(3)) : null,
    });
  });

  const sortedSnrs = rawRecords.map((r) => r.snrDb).sort((a, b) => a - b);
  const audit: RunAuditSummary = {
    rows_in: rowsIn,
    deduplicated: deduped,
    rows_out: predRows.length,
    missing_audio_pct: Number(((predRows.filter((r) => !r.audio_present).length / Math.max(1, predRows.length)) * 100).toFixed(1)),
    missing_image_pct: Number(((predRows.filter((r) => !r.image_present).length / Math.max(1, predRows.length)) * 100).toFixed(1)),
    missing_meta_pct: Number(((predRows.filter((r) => !r.meta_present).length / Math.max(1, predRows.length)) * 100).toFixed(1)),
    median_snr_db: Number((sortedSnrs[Math.floor(sortedSnrs.length / 2)] ?? 0).toFixed(1)),
    embedding_norm_drift: normDrift,
    config_path: 'interactive-ui-config',
    manifest_path: manifest ? manifest.fileName : `${audioFiles.length} audio / ${imageFiles.length} image files`,
    last_run_iso: new Date().toISOString(),
  };

  // Sanity check 22-column contract
  const missingCols = MANDATORY_COLUMNS.filter((c) => !(c in predRows[0]));
  if (missingCols.length > 0) {
    throw new Error(`Internal contract error: missing output columns ${missingCols.join(', ')}`);
  }

  log(`Pipeline complete: ${predRows.length} rows triaged strictly into the 22-column output schema.`);

  return {
    rows: predRows,
    clusters: clusterSummaries,
    scorecard,
    rocPoints,
    audit,
    calibration: {
      auto_calibrated: config.autoCalibrate,
      temperature_audio: tAudio,
      temperature_image: tImage,
      temperature_meta: tMeta,
      ece_before: eceBefore,
      ece_after: eceAfter,
      n_known_classes: knownClasses.length,
      subcenters_per_class: config.subcentersPerClass,
      has_ground_truth: hasGroundTruth,
      debias_variance_reduction_pct: varReductionPct,
      thresholds_auto_derived: thresholdsAutoDerived,
      derived_known_ood_max: effKnownOodMax,
      derived_unknown_ood_min: effUnknownOodMin,
      derived_unknown_novelty_min: effUnknownNoveltyMin,
      cosine_edge_threshold: config.cosineEdgeThreshold,
      min_cluster_size: config.minClusterSize,
    },
    habitatPriors,
    sourceLabel: manifest
      ? `Uploaded Dataset · ${manifest.fileName}`
      : `Uploaded Media · ${audioFiles.length} audio, ${imageFiles.length} image`,
    isRealUpload: true,
    runLogs: logs,
  };
}
