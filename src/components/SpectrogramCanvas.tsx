import React, { useEffect, useRef, useState } from 'react';
import { AudioProfile } from '../types/mission02';

interface SpectrogramCanvasProps {
  profile: AudioProfile;
  snrDb: number;
  peakWindow: [number, number];
  overlapPresent: boolean;
  pcenEnabled: boolean;
  playheadSec: number | null;
  realMatrixPcen?: number[][];
  realMatrixRaw?: number[][];
  realMaxFreqHz?: number;
}

/** Deterministic scientific PCEN / Log-Mel spectrogram renderer with peak window
 * overlay, interactive crosshair probe, and synchronized audio playhead. Renders
 * true STFT/Mel/PCEN matrices for uploaded audio files. */
export const SpectrogramCanvas: React.FC<SpectrogramCanvasProps> = ({
  profile,
  snrDb,
  peakWindow,
  overlapPresent,
  pcenEnabled,
  playheadSec,
  realMatrixPcen,
  realMatrixRaw,
  realMaxFreqHz,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [probe, setProbe] = useState<{ x: number; y: number; sec: number; khz: number } | null>(null);

  const duration = profile.duration_sec || 4.5;
  const maxFreqHz = realMaxFreqHz || 8000;
  const activeRealMatrix = pcenEnabled ? realMatrixPcen : realMatrixRaw ?? realMatrixPcen;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    const padLeft = 44;
    const padBottom = 26;
    const padTop = 10;
    const padRight = 10;
    const plotW = w - padLeft - padRight;
    const plotH = h - padTop - padBottom;

    // Dark clinical acoustic backdrop for high-contrast spectral ramp
    ctx.fillStyle = '#0F1815';
    ctx.fillRect(0, 0, w, h);

    // Build discrete spectral cell grid (real extracted matrix when uploaded audio is present)
    const cols = activeRealMatrix ? activeRealMatrix[0]?.length || 120 : 150;
    const rows = activeRealMatrix ? activeRealMatrix.length || 32 : 56;
    const cellW = plotW / cols;
    const cellH = plotH / rows;

    // Noise bed strength inversely scaled by SNR and reduced by PCEN toggle
    const rawNoise = Math.max(0.08, Math.min(0.75, (10 - snrDb) / 18));
    const noiseFloor = pcenEnabled ? rawNoise * 0.36 : rawNoise;

    const hash = (a: number, b: number) => {
      const s = Math.sin(a * 12.9898 + b * 78.233) * 43758.5453;
      return s - Math.floor(s);
    };

    for (let cx = 0; cx < cols; cx++) {
      const t = (cx / cols) * duration;
      const inPeak = t >= peakWindow[0] && t <= peakWindow[1];
      for (let ry = 0; ry < rows; ry++) {
        let energy = 0;
        if (activeRealMatrix) {
          const melIdx = rows - 1 - ry;
          energy = activeRealMatrix[melIdx]?.[cx] ?? 0;
        } else {
          const freq = ((rows - 1 - ry) / rows) * maxFreqHz;
          energy = hash(cx, ry) * noiseFloor;

          // Stationary rain/wind broadband bands (suppressed by PCEN)
          if (!pcenEnabled) {
            energy += (freq < 1800 ? 0.22 : 0.12) * rawNoise;
          }

          if (profile.call_type === 'rain_noise') {
            energy = 0.22 + hash(cx * 1.7, ry * 0.9) * (pcenEnabled ? 0.32 : 0.65);
          } else if (profile.call_type === 'whistle') {
            const sweep = (t - 0.6) % 0.85;
            if (t > 0.55 && t < 3.7 && sweep > 0 && sweep < 0.58) {
              const target =
                profile.base_freq_hz + (profile.peak_freq_hz - profile.base_freq_hz) * Math.sin((sweep / 0.58) * Math.PI);
              energy += Math.exp(-Math.pow((freq - target) / 190, 2)) * 0.96;
              energy += Math.exp(-Math.pow((freq - target * 1.9) / 220, 2)) * 0.34;
            }
          } else if (profile.call_type === 'chortle') {
            for (let i = 0; i < 8; i++) {
              const nt = 0.7 + i * 0.28;
              if (t >= nt && t <= nt + 0.18) {
                const target =
                  (i % 2 === 0 ? profile.base_freq_hz : profile.peak_freq_hz * 0.78) +
                  ((t - nt) / 0.18) * (i % 2 === 0 ? 780 : -640);
                energy += Math.exp(-Math.pow((freq - target) / 170, 2)) * 0.92;
              }
            }
          } else if (profile.call_type === 'frog_trill') {
            for (let b = 0; b < 3; b++) {
              const bs = 1.05 + b * 0.72;
              for (let p = 0; p < 5; p++) {
                const pt = bs + p * 0.065;
                if (Math.abs(t - pt) < 0.028) {
                  const target = profile.base_freq_hz + p * 260;
                  energy += Math.exp(-Math.pow((freq - target) / 210, 2)) * 1.0;
                  if (profile.secondary_freq_hz) {
                    energy += Math.exp(-Math.pow((freq - profile.secondary_freq_hz) / 240, 2)) * 0.62;
                  }
                }
              }
            }
          } else if (profile.call_type === 'owlet_hoot') {
            [1.4, 2.35, 3.2].forEach((nt) => {
              if (t >= nt && t <= nt + 0.45) {
                const target = profile.base_freq_hz + (1 - (t - nt) / 0.45) * 180;
                energy += Math.exp(-Math.pow((freq - target) / 120, 2)) * 0.98;
                energy += Math.exp(-Math.pow((freq - target * 1.5) / 140, 2)) * 0.42;
              }
            });
          } else if (profile.call_type === 'cicada_buzz') {
            if (t > 0.8 && t < 3.4) {
              energy += Math.exp(-Math.pow((freq - profile.peak_freq_hz) / 360, 2)) * (0.55 + 0.3 * Math.sin(t * 28));
            }
          }

          // Secondary overlapping call signature if present
          if (overlapPresent && t > 1.2 && t < 3.5) {
            const fSec = 1950 + Math.sin(t * 7.5) * 520;
            energy += Math.exp(-Math.pow((freq - fSec) / 160, 2)) * 0.56;
          }
        }

        const v = Math.max(0, Math.min(1, energy));
        // Botanical teal -> cyan -> amber scientific intensity ramp
        let r = 15, g = 24, b = 21;
        if (v < 0.35) {
          const u = v / 0.35;
          r = 15 + u * 2;
          g = 24 + u * 64;
          b = 21 + u * 62;
        } else if (v < 0.72) {
          const u = (v - 0.35) / 0.37;
          r = 17 + u * 18;
          g = 88 + u * 102;
          b = 83 + u * 68;
        } else {
          const u = (v - 0.72) / 0.28;
          r = 35 + u * 212;
          g = 190 + u * 20;
          b = 151 - u * 92;
        }
        ctx.fillStyle = `rgb(${Math.round(r)}, ${Math.round(g)}, ${Math.round(b)})`;
        ctx.fillRect(
          padLeft + cx * cellW,
          padTop + ry * cellH,
          Math.ceil(cellW),
          Math.ceil(cellH)
        );
        if (inPeak && v > 0.78) {
          ctx.fillStyle = 'rgba(255,232,163,0.16)';
          ctx.fillRect(padLeft + cx * cellW, padTop + ry * cellH, Math.ceil(cellW), Math.ceil(cellH));
        }
      }
    }

    // Subtle frequency gridlines
    ctx.strokeStyle = 'rgba(255,255,255,0.11)';
    ctx.lineWidth = 1;
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillStyle = '#9FB0A9';
    ctx.textAlign = 'right';
    [0, 2, 4, 6, 8].forEach((khz) => {
      const y = padTop + plotH * (1 - (khz * 1000) / maxFreqHz);
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();
      ctx.fillText(`${khz}k`, padLeft - 6, y + 3);
    });

    // Time axis ticks
    ctx.textAlign = 'center';
    for (let s = 0; s <= 4; s++) {
      const x = padLeft + (s / duration) * plotW;
      ctx.fillText(`${s.toFixed(1)}s`, x, h - 8);
    }

    // Peak attention window highlight bracket
    const px1 = padLeft + (peakWindow[0] / duration) * plotW;
    const px2 = padLeft + (peakWindow[1] / duration) * plotW;
    ctx.strokeStyle = '#F3B44C';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(px1, padTop + 1, px2 - px1, plotH - 2);
    ctx.setLineDash([]);
    ctx.fillStyle = '#F3B44C';
    ctx.textAlign = 'left';
    ctx.fillText(
      `Peak ${peakWindow[0].toFixed(1)}–${peakWindow[1].toFixed(1)}s`,
      px1 + 5,
      padTop + 13
    );

    // Live audio playhead
    if (playheadSec !== null) {
      const phX = padLeft + Math.min(1, Math.max(0, playheadSec / duration)) * plotW;
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(phX, padTop);
      ctx.lineTo(phX, padTop + plotH);
      ctx.stroke();
    }

    // Interactive probe crosshair
    if (probe) {
      ctx.strokeStyle = 'rgba(255,255,255,0.45)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(probe.x, padTop);
      ctx.lineTo(probe.x, padTop + plotH);
      ctx.moveTo(padLeft, probe.y);
      ctx.lineTo(padLeft + plotW, probe.y);
      ctx.stroke();
    }
  }, [profile, snrDb, peakWindow, overlapPresent, pcenEnabled, playheadSec, probe, duration, activeRealMatrix, maxFreqHz]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const scaleX = e.currentTarget.width / rect.width;
    const scaleY = e.currentTarget.height / rect.height;
    const x = (e.clientX - rect.left) * scaleX;
    const y = (e.clientY - rect.top) * scaleY;
    const padLeft = 44;
    const padTop = 10;
    const plotW = e.currentTarget.width - 54;
    const plotH = e.currentTarget.height - 36;
    if (x >= padLeft && x <= padLeft + plotW && y >= padTop && y <= padTop + plotH) {
      const sec = ((x - padLeft) / plotW) * duration;
      const khz = ((1 - (y - padTop) / plotH) * maxFreqHz) / 1000;
      setProbe({ x, y, sec, khz });
    } else {
      setProbe(null);
    }
  };

  return (
    <div className="relative w-full">
      <canvas
        ref={canvasRef}
        width={680}
        height={230}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setProbe(null)}
        className="w-full h-auto rounded-md cursor-crosshair block border border-line"
        aria-label="Synchronized PCEN log-mel spectrogram"
      />
      <div className="flex items-center justify-between mt-2 text-xs font-mono tabular-nums text-ink-muted">
        <span>
          {pcenEnabled ? 'PCEN denoising active' : 'Raw log-mel (rain/wind visible)'} · 32 kHz STFT
        </span>
        <span>
          {probe
            ? `Probe: ${probe.sec.toFixed(2)} s · ${probe.khz.toFixed(2)} kHz`
            : overlapPresent
            ? 'Secondary overlapping vocalization detected'
            : 'Move cursor to probe time / frequency'}
        </span>
      </div>
    </div>
  );
};
