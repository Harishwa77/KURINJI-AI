import { OcclusionBox } from '../types/mission02';

export interface ExtractedAudioFeatures {
  audioUrl: string;
  embedding: number[]; // L2-normalized 32-dim acoustic embedding
  snrDb: number;
  bioEnergy: number;
  spectralFlatness: number;
  baseFreqHz: number;
  peakFreqHz: number;
  durationSec: number;
  peakWindowSec: [number, number];
  overlapDetected: boolean;
  spectrogramPcen: number[][]; // [melBins][timeFrames] 0..1
  spectrogramRaw: number[][];  // [melBins][timeFrames] 0..1
  maxFreqHz: number;
}

export interface ExtractedImageFeatures {
  imageUrl: string;
  embedding: number[]; // L2-normalized 32-dim visual embedding
  blurScore: number;   // 0..1 normalized Laplacian variance
  meanLuma: number;
  occlusionBoxes: OcclusionBox[];
}

function l2Normalize(vec: number[]): number[] {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq) || 1;
  return vec.map((v) => v / norm);
}

/** In-place iterative Cooley-Tukey radix-2 FFT */
function fftRadix2(re: Float32Array, im: Float32Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      const half = len >> 1;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextRe;
      }
    }
  }
}

function hzToMel(hz: number): number {
  return 2595 * Math.log10(1 + hz / 700);
}
function melToHz(mel: number): number {
  return 700 * (Math.pow(10, mel / 2595) - 1);
}

/** Real bioacoustic signal extraction via Web Audio API + STFT + Mel Filterbank + PCEN. */
export async function extractAudioFeatures(file: File): Promise<ExtractedAudioFeatures> {
  const audioUrl = URL.createObjectURL(file);
  const arrayBuffer = await file.arrayBuffer();

  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();

  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const sr = decoded.sampleRate;
    const durationSec = Math.max(0.2, decoded.duration);

    // Mix down to mono and analyze up to first 12 seconds for fast deterministic extraction
    const maxSamples = Math.min(decoded.length, Math.floor(sr * 12));
    const mono = new Float32Array(maxSamples);
    const ch0 = decoded.getChannelData(0);
    if (decoded.numberOfChannels > 1) {
      const ch1 = decoded.getChannelData(1);
      for (let i = 0; i < maxSamples; i++) mono[i] = 0.5 * (ch0[i] + ch1[i]);
    } else {
      mono.set(ch0.subarray(0, maxSamples));
    }

    const fftSize = 512;
    const nBins = fftSize >> 1;
    const nMels = 32;
    const maxFreqHz = Math.min(8000, sr / 2);
    const minFreqHz = 120;

    // Build triangular Mel filterbank weights
    const melMin = hzToMel(minFreqHz);
    const melMax = hzToMel(maxFreqHz);
    const melPts = Array.from({ length: nMels + 2 }, (_, i) =>
      melToHz(melMin + (i / (nMels + 1)) * (melMax - melMin))
    );
    const binIdx = melPts.map((f) => Math.min(nBins - 1, Math.floor((f / (sr / 2)) * nBins)));

    // Compute up to 120 evenly spaced STFT frames
    const targetFrames = Math.min(120, Math.max(16, Math.floor((maxSamples - fftSize) / 256)));
    const hop = Math.max(1, Math.floor((maxSamples - fftSize) / Math.max(1, targetFrames - 1)));

    // Hann window
    const hann = new Float32Array(fftSize);
    for (let i = 0; i < fftSize; i++) {
      hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (fftSize - 1)));
    }

    const melMatrix: number[][] = Array.from({ length: nMels }, () => new Array(targetFrames).fill(0));
    const frameEnergies: number[] = [];
    const frameFlatness: number[] = [];
    const framePeakFreqs: number[] = [];

    const re = new Float32Array(fftSize);
    const im = new Float32Array(fftSize);

    for (let f = 0; f < targetFrames; f++) {
      const start = Math.min(maxSamples - fftSize, f * hop);
      for (let i = 0; i < fftSize; i++) {
        re[i] = mono[Math.max(0, start + i)] * hann[i];
        im[i] = 0;
      }
      fftRadix2(re, im);

      const mag = new Float32Array(nBins);
      let eSum = 0;
      let logSum = 0;
      let peakBin = 1;
      let peakVal = -1;

      for (let b = 1; b < nBins; b++) {
        const m = Math.sqrt(re[b] * re[b] + im[b] * im[b]) / fftSize;
        mag[b] = m;
        eSum += m;
        logSum += Math.log(m + 1e-8);
        const freq = (b / nBins) * (sr / 2);
        if (freq >= minFreqHz && freq <= maxFreqHz && m > peakVal) {
          peakVal = m;
          peakBin = b;
        }
      }

      const arithMean = eSum / (nBins - 1) + 1e-9;
      const geomMean = Math.exp(logSum / (nBins - 1));
      frameEnergies.push(arithMean);
      frameFlatness.push(Math.min(1, geomMean / arithMean));
      framePeakFreqs.push((peakBin / nBins) * (sr / 2));

      // Apply Mel filterbank
      for (let m = 0; m < nMels; m++) {
        const left = binIdx[m];
        const center = Math.max(left + 1, binIdx[m + 1]);
        const right = Math.max(center + 1, binIdx[m + 2]);
        let sum = 0;
        let wSum = 0;
        for (let b = left; b < right && b < nBins; b++) {
          const w = b <= center ? (b - left) / Math.max(1, center - left) : (right - b) / Math.max(1, right - center);
          sum += mag[b] * w;
          wSum += w;
        }
        melMatrix[m][f] = wSum > 0 ? sum / wSum : 0;
      }
    }

    // True PCEN: per-channel temporal smoothing + dynamic compression
    const alpha = 0.08;
    const gain = 0.92;
    const bias = 1.6;
    const power = 0.5;
    const eps = 1e-6;
    const pcenMatrix: number[][] = Array.from({ length: nMels }, () => new Array(targetFrames).fill(0));
    const rawMatrix: number[][] = Array.from({ length: nMels }, () => new Array(targetFrames).fill(0));

    let rawMax = 1e-6;
    let pcenMax = 1e-6;
    for (let m = 0; m < nMels; m++) {
      let smooth = melMatrix[m][0];
      for (let f = 0; f < targetFrames; f++) {
        const x = Math.max(0, melMatrix[m][f]);
        smooth = (1 - alpha) * smooth + alpha * x;
        const val = Math.pow(x / Math.pow(eps + smooth, gain) + bias, power) - Math.pow(bias, power);
        pcenMatrix[m][f] = val;
        const logVal = Math.log1p(x * 800);
        rawMatrix[m][f] = logVal;
        if (val > pcenMax) pcenMax = val;
        if (logVal > rawMax) rawMax = logVal;
      }
    }

    // Normalize both matrices cleanly into [0, 1] for visualization & embedding
    for (let m = 0; m < nMels; m++) {
      for (let f = 0; f < targetFrames; f++) {
        pcenMatrix[m][f] = Math.min(1, Math.max(0, pcenMatrix[m][f] / pcenMax));
        rawMatrix[m][f] = Math.min(1, Math.max(0, rawMatrix[m][f] / rawMax));
      }
    }

    // Robust frame-percentile SNR (90th bio peak vs 20th noise floor)
    const sortedE = [...frameEnergies].sort((a, b) => a - b);
    const noiseFloor = sortedE[Math.floor(sortedE.length * 0.2)] || 1e-7;
    const sigPeak = sortedE[Math.floor(sortedE.length * 0.9)] || noiseFloor;
    const snrDb = Math.max(-8, Math.min(26, 10 * Math.log10(sigPeak / Math.max(noiseFloor, 1e-7))));

    const meanFlatness =
      frameFlatness.reduce((a, b) => a + b, 0) / Math.max(1, frameFlatness.length);
    // Biological vocalizations have lower spectral flatness (more tonal) + higher SNR
    const bioEnergy = Math.max(
      0.08,
      Math.min(0.98, 0.55 * (1 - meanFlatness) + 0.45 * Math.min(1, Math.max(0, (snrDb + 4) / 16)))
    );

    // Attention-pooled peak window detection (sliding window over frame salience)
    const winLen = Math.max(4, Math.floor(targetFrames * 0.28));
    let bestStart = 0;
    let bestScore = -1;
    const salience = frameEnergies.map((e, i) => e * (1 - frameFlatness[i] * 0.65));
    for (let i = 0; i <= targetFrames - winLen; i++) {
      let s = 0;
      for (let k = 0; k < winLen; k++) s += salience[i + k];
      if (s > bestScore) {
        bestScore = s;
        bestStart = i;
      }
    }
    const peakStartSec = Number(((bestStart / targetFrames) * Math.min(durationSec, 12)).toFixed(2));
    const peakEndSec = Number(
      (((bestStart + winLen) / targetFrames) * Math.min(durationSec, 12)).toFixed(2)
    );

    // Secondary overlapping call check (2 distinct spectral peaks active simultaneously)
    let dualPeakFrames = 0;
    for (let f = bestStart; f < Math.min(targetFrames, bestStart + winLen); f++) {
      let localPeaks = 0;
      for (let m = 2; m < nMels - 2; m++) {
        const v = pcenMatrix[m][f];
        if (v > 0.52 && v > pcenMatrix[m - 1][f] && v > pcenMatrix[m + 1][f]) localPeaks++;
      }
      if (localPeaks >= 2) dualPeakFrames++;
    }
    const overlapDetected = dualPeakFrames > winLen * 0.35;

    // Extract active-window frequency bounds
    const activeFreqs = framePeakFreqs.slice(bestStart, bestStart + winLen).sort((a, b) => a - b);
    const baseFreqHz = Math.round(activeFreqs[Math.floor(activeFreqs.length * 0.2)] || 800);
    const peakFreqHz = Math.round(activeFreqs[Math.floor(activeFreqs.length * 0.85)] || 2400);

    // Build real 32-dim acoustic embedding (16 PCEN band means + 16 band deltas/stds)
    const bandMeans = new Array(16).fill(0);
    const bandStds = new Array(16).fill(0);
    for (let b = 0; b < 16; b++) {
      const m0 = b * 2;
      const m1 = b * 2 + 1;
      let sum = 0;
      for (let f = 0; f < targetFrames; f++) {
        sum += 0.5 * (pcenMatrix[m0][f] + pcenMatrix[m1][f]);
      }
      const mean = sum / targetFrames;
      bandMeans[b] = mean;
      let vSum = 0;
      for (let f = 0; f < targetFrames; f++) {
        const d = 0.5 * (pcenMatrix[m0][f] + pcenMatrix[m1][f]) - mean;
        vSum += d * d;
      }
      bandStds[b] = Math.sqrt(vSum / targetFrames);
    }

    return {
      audioUrl,
      embedding: l2Normalize([...bandMeans, ...bandStds]),
      snrDb: Number(snrDb.toFixed(1)),
      bioEnergy: Number(bioEnergy.toFixed(3)),
      spectralFlatness: Number(meanFlatness.toFixed(3)),
      baseFreqHz,
      peakFreqHz,
      durationSec: Number(durationSec.toFixed(2)),
      peakWindowSec: [peakStartSec, peakEndSec],
      overlapDetected,
      spectrogramPcen: pcenMatrix,
      spectrogramRaw: rawMatrix,
      maxFreqHz,
    };
  } finally {
    ctx.close().catch(() => {});
  }
}

/** Real camera-trap computer vision extraction: Laplacian variance blur_score,
 * 4x4 patch occlusion detection, and patch-attention-pooled 32-dim visual embedding. */
export async function extractImageFeatures(file: File): Promise<ExtractedImageFeatures> {
  const imageUrl = URL.createObjectURL(file);

  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error(`Unable to decode image ${file.name}`));
    el.src = imageUrl;
  });

  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Canvas 2D unavailable for image analysis');
  }

  ctx.drawImage(img, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);

  const gray = new Float32Array(size * size);
  let lumaSum = 0;
  for (let i = 0; i < size * size; i++) {
    const r = data[i * 4] / 255;
    const g = data[i * 4 + 1] / 255;
    const b = data[i * 4 + 2] / 255;
    const l = 0.299 * r + 0.587 * g + 0.114 * b;
    gray[i] = l;
    lumaSum += l;
  }
  const meanLuma = lumaSum / (size * size);

  // True 2D discrete Laplacian variance sharpness
  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  const lapMap = new Float32Array(size * size);
  for (let y = 1; y < size - 1; y++) {
    for (let x = 1; x < size - 1; x++) {
      const idx = y * size + x;
      const lap =
        -4 * gray[idx] +
        gray[idx - 1] +
        gray[idx + 1] +
        gray[idx - size] +
        gray[idx + size];
      lapMap[idx] = lap;
      lapSum += lap;
      lapSqSum += lap * lap;
      lapCount++;
    }
  }
  const lapMean = lapSum / lapCount;
  const lapVar = Math.max(0, lapSqSum / lapCount - lapMean * lapMean);
  // Scaled relative to natural wildlife JPEG sharpness (~0.008 variance -> sharp)
  const blurScore = Math.max(0.04, Math.min(0.98, Math.sqrt(lapVar) / 0.11));

  // 4x4 patch occlusion/visibility audit
  const grid = 4;
  const patchSize = size / grid;
  const occlusionBoxes: OcclusionBox[] = [];
  const patchVec: number[] = [];

  const rHist = new Array(6).fill(0);
  const gHist = new Array(6).fill(0);
  const bHist = new Array(6).fill(0);

  let weightedEdgeX = 0;
  let weightedEdgeY = 0;
  let weightTotal = 0;

  for (let gy = 0; gy < grid; gy++) {
    for (let gx = 0; gx < grid; gx++) {
      let pLuma = 0;
      let pLapSq = 0;
      let pCnt = 0;
      for (let py = gy * patchSize; py < (gy + 1) * patchSize; py++) {
        for (let px = gx * patchSize; px < (gx + 1) * patchSize; px++) {
          const i = py * size + px;
          pLuma += gray[i];
          pLapSq += lapMap[i] * lapMap[i];
          pCnt++;
          if (px > 0 && px < size - 1 && py > 0 && py < size - 1) {
            const dx = gray[i + 1] - gray[i - 1];
            const dy = gray[i + size] - gray[i - size];
            const visW = Math.max(0.05, gray[i]);
            weightedEdgeX += Math.abs(dx) * visW;
            weightedEdgeY += Math.abs(dy) * visW;
            weightTotal += visW;
          }
          // Accumulate RGB histogram
          rHist[Math.min(5, Math.floor((data[i * 4] / 256) * 6))]++;
          gHist[Math.min(5, Math.floor((data[i * 4 + 1] / 256) * 6))]++;
          bHist[Math.min(5, Math.floor((data[i * 4 + 2] / 256) * 6))]++;
        }
      }
      const meanP = pLuma / pCnt;
      const sharpP = Math.sqrt(pLapSq / pCnt);
      patchVec.push(meanP);

      // Flag dark/occluded or ultra-blurry fog patches (limit to top 3 boxes)
      if (occlusionBoxes.length < 3 && (meanP < 0.14 || sharpP < 0.018)) {
        occlusionBoxes.push({
          x: Number((gx / grid).toFixed(2)),
          y: Number((gy / grid).toFixed(2)),
          w: Number((1 / grid).toFixed(2)),
          h: Number((1 / grid).toFixed(2)),
          label: meanP < 0.14 ? 'low_light_occlusion' : 'blur_fog_patch',
        });
      }
    }
  }

  // Normalize color histograms & combine with 16 spatial patch luminances (total 32-dim L2 embedding)
  const pxTotal = size * size;
  const rgbSmall = [
    ...rHist.slice(0, 5).map((c) => c / pxTotal),
    ...gHist.slice(0, 5).map((c) => c / pxTotal),
    ...bHist.slice(0, 4).map((c) => c / pxTotal),
    weightedEdgeX / Math.max(1, weightTotal) * 4,
    weightedEdgeY / Math.max(1, weightTotal) * 4,
  ];
  const embedding = l2Normalize([...patchVec, ...rgbSmall]);

  return {
    imageUrl,
    embedding,
    blurScore: Number(blurScore.toFixed(3)),
    meanLuma: Number(meanLuma.toFixed(3)),
    occlusionBoxes,
  };
}
