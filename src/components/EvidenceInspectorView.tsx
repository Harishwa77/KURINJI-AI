import React, { useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Eye, EyeOff, Pause, Play, Volume2 } from 'lucide-react';
import { HABITAT_PRIOR_TABLE } from '../lib/missionData';
import { playBioacousticSample } from '../lib/audioSynth';
import { CalibrationSummary, PredictionRow, TriageStatus } from '../types/mission02';
import { SpectrogramCanvas } from './SpectrogramCanvas';

interface EvidenceInspectorViewProps {
  sample: PredictionRow | null;
  allRows: PredictionRow[];
  habitatPriorsMap?: Record<string, Record<string, number>>;
  calibration?: CalibrationSummary | null;
  onSelectSample: (id: string) => void;
  onOpenUpload: () => void;
}

const TRIAGE_STYLE: Record<TriageStatus, { label: string; glyph: string; tone: string; bg: string }> = {
  UNKNOWN_CLUSTER: {
    label: 'UNKNOWN_CLUSTER',
    glyph: '◆',
    tone: 'text-crimson',
    bg: 'bg-crimson-soft border-crimson/25',
  },
  REVIEW_CONFLICT_OR_LOW_CONF: {
    label: 'REVIEW_CONFLICT_OR_LOW_CONF',
    glyph: '▲',
    tone: 'text-amber',
    bg: 'bg-amber-soft border-amber/25',
  },
  KNOWN_SPECIES: {
    label: 'KNOWN_SPECIES',
    glyph: '●',
    tone: 'text-accent',
    bg: 'bg-accent-soft border-accent/25',
  },
  ENVIRONMENTAL_NOISE: {
    label: 'ENVIRONMENTAL_NOISE',
    glyph: '×',
    tone: 'text-slate-blue',
    bg: 'bg-slate-blue-soft border-slate-blue/25',
  },
};

export const EvidenceInspectorView: React.FC<EvidenceInspectorViewProps> = ({
  sample,
  allRows,
  habitatPriorsMap,
  calibration,
  onSelectSample,
  onOpenUpload,
}) => {
  const [pcenEnabled, setPcenEnabled] = useState(true);
  const [showOcclusion, setShowOcclusion] = useState(true);
  const [imgFailed, setImgFailed] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [playheadSec, setPlayheadSec] = useState<number | null>(null);
  const stopAudioRef = useRef<(() => void) | null>(null);

  const sampleId = sample?.sample_id ?? '';
  const idx = sample ? allRows.findIndex((r) => r.sample_id === sample.sample_id) : -1;
  const prevRow = idx > 0 ? allRows[idx - 1] : null;
  const nextRow = idx >= 0 && idx < allRows.length - 1 ? allRows[idx + 1] : null;

  useEffect(() => {
    setImgFailed(false);
    stopAudioRef.current?.();
    stopAudioRef.current = null;
    setPlaying(false);
    setPlayheadSec(null);
    return () => {
      stopAudioRef.current?.();
    };
  }, [sampleId]);

  if (!sample) {
    return (
      <div className="bg-surface border border-line rounded-md p-12 text-center space-y-4">
        <p className="text-xs font-mono text-ink-muted">No Observation Selected</p>
        <h1 className="text-2xl font-semibold tracking-tight text-ink">
          Upload data to inspect multimodal evidence
        </h1>
        <p className="text-sm text-ink-secondary max-w-lg mx-auto leading-relaxed">
          Spectrograms, camera-trap frames, occlusion boxes, modality weights, and habitat prior audits populate live once you run your dataset.
        </p>
        <button
          onClick={onOpenUpload}
          className="px-4 py-2 text-xs font-semibold text-white bg-accent hover:bg-accent-hover rounded-md transition-colors"
        >
          Go to Upload &amp; Run
        </button>
      </div>
    );
  }

  const toggleAudio = () => {
    if (playing) {
      stopAudioRef.current?.();
      stopAudioRef.current = null;
      setPlaying(false);
      setPlayheadSec(null);
      return;
    }
    setPlaying(true);

    // Play genuine uploaded audio file when available
    if (sample.evidence.audio_url) {
      const audio = new Audio(sample.evidence.audio_url);
      let rafId = 0;
      const tick = () => {
        setPlayheadSec(audio.currentTime);
        if (!audio.paused && !audio.ended) {
          rafId = requestAnimationFrame(tick);
        }
      };
      audio.onended = () => {
        cancelAnimationFrame(rafId);
        setPlaying(false);
        setPlayheadSec(null);
        stopAudioRef.current = null;
      };
      audio.onerror = () => {
        cancelAnimationFrame(rafId);
        setPlaying(false);
        setPlayheadSec(null);
        stopAudioRef.current = null;
      };
      audio.play().then(() => {
        rafId = requestAnimationFrame(tick);
      }).catch(() => {
        setPlaying(false);
        setPlayheadSec(null);
      });
      stopAudioRef.current = () => {
        cancelAnimationFrame(rafId);
        audio.pause();
      };
      return;
    }

    stopAudioRef.current = playBioacousticSample(
      sample.evidence.audio_profile,
      sample.snr_db,
      (sec) => setPlayheadSec(sec),
      () => {
        setPlaying(false);
        setPlayheadSec(null);
        stopAudioRef.current = null;
      }
    );
  };

  const tStyle = TRIAGE_STYLE[sample.triage_status];
  const ev = sample.evidence;
  const activePriorTable = habitatPriorsMap ?? HABITAT_PRIOR_TABLE;
  const refSpeciesForHabitat =
    sample.top_k[0]?.species && activePriorTable[sample.top_k[0].species]
      ? sample.top_k[0].species
      : Object.keys(activePriorTable)[0] ?? 'Montecincla cachinnans';
  const habitatPriors = activePriorTable[refSpeciesForHabitat] || {};

  return (
    <div className="space-y-6">
      {/* Sample Selector & Navigation Bar */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-line pb-5">
        <div>
          <div className="flex flex-wrap items-center gap-2 text-xs font-mono text-ink-muted mb-1">
            <span>{sample.sample_id}</span>
            <span>·</span>
            <span>Split: {sample.split}</span>
            <span>·</span>
            <span>{ev.recorder_id}</span>
            <span>·</span>
            <span>{ev.captured_at.replace('T', ' ').slice(0, 16)} UTC</span>
          </div>
          <h1 className="text-2xl font-semibold tracking-tight text-ink">
            {sample.cluster_id !== 'NONE'
              ? `${sample.cluster_id} — ${ev.common_name}`
              : `${ev.common_name}`}
          </h1>
          <p className="text-sm text-ink-secondary mt-1 max-w-3xl leading-relaxed">
            {sample.explanation_1line}
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <span className={`px-3 py-1.5 text-xs font-mono font-medium rounded border ${tStyle.bg} ${tStyle.tone} whitespace-nowrap`}>
            {tStyle.glyph} {tStyle.label}
          </span>
          <button
            onClick={() => prevRow && onSelectSample(prevRow.sample_id)}
            disabled={!prevRow}
            className="p-2 border border-line rounded bg-surface text-ink-secondary hover:text-ink disabled:opacity-40"
            aria-label="Previous sample"
          >
            <ChevronLeft className="w-4 h-4" />
          </button>
          <button
            onClick={() => nextRow && onSelectSample(nextRow.sample_id)}
            disabled={!nextRow}
            className="p-2 border border-line rounded bg-surface text-ink-secondary hover:text-ink disabled:opacity-40"
            aria-label="Next sample"
          >
            <ChevronRight className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Primary Two-Column Multimodal Evidence Stage */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Audio Spectrogram Panel (7 cols) */}
        <div className="lg:col-span-7 bg-surface border border-line rounded-md p-5 flex flex-col justify-between gap-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-ink">Synchronized Bioacoustic Spectrogram</h2>
              <p className="text-xs text-ink-muted font-mono tabular-nums mt-0.5">
                SNR {sample.snr_db >= 0 ? '+' : ''}
                {sample.snr_db.toFixed(1)} dB · Peak window {ev.peak_window_sec[0].toFixed(2)}–{ev.peak_window_sec[1].toFixed(2)} s ·{' '}
                {ev.audio_profile.base_freq_hz}–{ev.audio_profile.peak_freq_hz} Hz
                {ev.overlap_present ? (
                  <span className="text-amber font-semibold"> · Overlap detected</span>
                ) : null}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                onClick={() => setPcenEnabled((v) => !v)}
                className="px-2.5 py-1.5 text-xs font-medium border border-line rounded bg-surface-muted hover:bg-line text-ink whitespace-nowrap shrink-0"
              >
                {pcenEnabled ? 'Compare Raw STFT' : 'Apply PCEN'}
              </button>
              <button
                onClick={toggleAudio}
                disabled={!sample.audio_present}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded bg-accent text-white hover:bg-accent-hover disabled:opacity-40 whitespace-nowrap shrink-0"
              >
                {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                {playing ? 'Stop Audio' : 'Play Call'}
              </button>
            </div>
          </div>

          {sample.audio_present ? (
            <SpectrogramCanvas
              profile={ev.audio_profile}
              snrDb={sample.snr_db}
              peakWindow={ev.peak_window_sec}
              overlapPresent={ev.overlap_present}
              pcenEnabled={pcenEnabled}
              playheadSec={playheadSec}
              realMatrixPcen={ev.spectrogram_pcen}
              realMatrixRaw={ev.spectrogram_raw}
              realMaxFreqHz={ev.spectrogram_max_hz}
            />
          ) : (
            <div className="h-[230px] rounded-md border border-dashed border-line-strong bg-surface-muted/60 flex flex-col items-center justify-center text-center px-6">
              <Volume2 className="w-6 h-6 text-ink-muted mb-2" />
              <p className="text-sm font-medium text-ink">Audio Modality Missing</p>
              <p className="text-xs text-ink-muted mt-1">
                Reliability-weighted fusion redistributed weight automatically to vision and habitat metadata.
              </p>
            </div>
          )}

          {/* Modality Confidence & Reliability Weight Bars */}
          <div className="pt-3 border-t border-line grid grid-cols-1 sm:grid-cols-3 gap-4">
            {[
              {
                label: 'Audio Encoder',
                present: sample.audio_present,
                conf: ev.audio_conf,
                weight: ev.weights.audio,
                top: ev.audio_top_species,
                barColor: 'bg-accent',
              },
              {
                label: 'Vision Encoder',
                present: sample.image_present,
                conf: ev.image_conf,
                weight: ev.weights.image,
                top: ev.image_top_species,
                barColor: 'bg-slate-blue',
              },
              {
                label: 'Habitat Prior',
                present: sample.meta_present,
                conf: ev.meta_conf,
                weight: ev.weights.meta,
                top: ev.habitat ? ev.habitat.replace(/_/g, ' ') : null,
                barColor: 'bg-amber',
              },
            ].map((m) => (
              <div key={m.label} className="space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-ink">{m.label}</span>
                  <span className="font-mono tabular-nums text-ink-muted">
                    w={m.weight.toFixed(2)}
                  </span>
                </div>
                <div className="h-2 w-full bg-surface-muted rounded overflow-hidden">
                  <div
                    className={`h-full ${m.present ? m.barColor : 'bg-line-strong'} transition-all`}
                    style={{ width: `${m.present && m.conf !== null ? Math.round(m.conf * 100) : 0}%` }}
                  />
                </div>
                <div className="flex items-center justify-between text-[11px] text-ink-muted font-mono tabular-nums">
                  <span className="truncate max-w-[140px]">
                    {m.present ? (m.top ?? 'No signal') : 'Dropped'}
                  </span>
                  <span>
                    {m.present && m.conf !== null ? `${(m.conf * 100).toFixed(0)}%` : '—'}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Camera-Trap Image Panel with Occlusion Overlay (5 cols) */}
        <div className="lg:col-span-5 bg-surface border border-line rounded-md p-5 flex flex-col justify-between gap-4">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-ink">Camera-Trap Evidence Frame</h2>
              <p className="text-xs text-ink-muted font-mono tabular-nums mt-0.5">
                Sharpness: {sample.image_present ? sample.blur_score.toFixed(2) : 'N/A'} ·{' '}
                {ev.occlusion_boxes.length} occlusion {ev.occlusion_boxes.length === 1 ? 'box' : 'boxes'}
              </p>
            </div>
            {ev.occlusion_boxes.length > 0 && (
              <button
                onClick={() => setShowOcclusion((v) => !v)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium border border-line rounded bg-surface-muted hover:bg-line text-ink whitespace-nowrap shrink-0"
              >
                {showOcclusion ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                {showOcclusion ? 'Hide Boxes' : 'Show Boxes'}
              </button>
            )}
          </div>

          <div className="relative aspect-[4/3] w-full rounded-md overflow-hidden bg-surface-muted border border-line">
            {sample.image_present && ev.image_url && !imgFailed ? (
              <>
                <img
                  src={ev.image_url}
                  alt={`Camera-trap capture ${sample.sample_id} of ${ev.common_name}`}
                  referrerPolicy="no-referrer"
                  onError={() => setImgFailed(true)}
                  className="w-full h-full object-cover"
                />
                {showOcclusion &&
                  ev.occlusion_boxes.map((box, i) => (
                    <div
                      key={i}
                      style={{
                        left: `${box.x * 100}%`,
                        top: `${box.y * 100}%`,
                        width: `${box.w * 100}%`,
                        height: `${box.h * 100}%`,
                      }}
                      className="absolute border-2 border-dashed border-amber bg-amber/15 pointer-events-none"
                    >
                      <span className="absolute -top-5 left-0 bg-ink/85 text-white text-[10px] font-mono px-1.5 py-0.5 rounded whitespace-nowrap">
                        {box.label}
                      </span>
                    </div>
                  ))}
                <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/75 via-black/30 to-transparent px-3 py-2 flex items-center justify-between text-[11px] font-mono text-white">
                  <span>{ev.habitat ? ev.habitat.replace(/_/g, ' ') : 'unknown habitat'}</span>
                  <span>
                    {ev.elevation_m ? `${ev.elevation_m} m` : 'elev N/A'} ·{' '}
                    {ev.lat ? `${ev.lat.toFixed(3)}°N` : 'GPS N/A'}
                  </span>
                </div>
              </>
            ) : sample.image_present ? (
              <div className="w-full h-full flex flex-col items-center justify-center px-6 text-center">
                <p className="text-xs font-mono text-slate-blue mb-1">VISUAL EMBEDDING ACTIVE</p>
                <p className="text-sm font-semibold text-ink">Manifest Vision Feature Vector</p>
                <p className="text-xs text-ink-muted mt-1.5 max-w-xs leading-relaxed">
                  Sharpness {sample.blur_score.toFixed(2)}
                  {ev.image_top_species ? ` · Top visual match: ${ev.image_top_species}` : ''}
                  {ev.image_conf !== null ? ` (${(ev.image_conf * 100).toFixed(0)}%)` : ''}. Pair a matching <span className="font-mono">.jpg/.png</span> file by stem on Upload to render the raw frame.
                </p>
              </div>
            ) : (
              <div className="w-full h-full flex flex-col items-center justify-center px-6 text-center">
                <p className="text-sm font-semibold text-ink">Audio-Only Observation</p>
                <p className="text-xs text-ink-muted mt-1.5 max-w-xs leading-relaxed">
                  No camera-trap image available for {sample.sample_id}. Modality-dropout calibration preserves open-set novelty scoring using audio + ecology.
                </p>
              </div>
            )}
          </div>

          <div className="grid grid-cols-3 gap-3 pt-2 border-t border-line text-xs font-mono tabular-nums">
            <div>
              <span className="text-ink-muted block text-[11px]">Cal. Confidence</span>
              <span className="font-semibold text-ink text-sm">
                {(sample.cal_confidence * 100).toFixed(1)}%
              </span>
            </div>
            <div>
              <span className="text-ink-muted block text-[11px]">OOD Score</span>
              <span
                className={`font-semibold text-sm ${
                  sample.ood_score >= (calibration?.derived_unknown_ood_min ?? 0.18)
                    ? 'text-crimson'
                    : 'text-ink'
                }`}
              >
                {sample.ood_score.toFixed(3)}
              </span>
            </div>
            <div>
              <span className="text-ink-muted block text-[11px]">Novelty Score</span>
              <span
                className={`font-semibold text-sm ${
                  sample.novelty_score >= (calibration?.derived_unknown_novelty_min ?? 0.16)
                    ? 'text-crimson'
                    : 'text-ink'
                }`}
              >
                {sample.novelty_score.toFixed(3)}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Bottom Diagnostics Row: Conflict & Top-K + Ecological Habitat Prior */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Top-K & Conflict Diagnostics */}
        <div className="bg-surface border border-line rounded-md p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-ink">Top-K Calibrated Probabilities &amp; Conflict Audit</h2>
            <span className="text-xs font-mono text-ink-muted">
              conflict: {sample.conflict_type}
            </span>
          </div>

          <div className="space-y-3">
            {sample.top_k.map((entry, i) => (
              <div key={entry.species} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-ink">
                    {i + 1}. {entry.species}
                  </span>
                  <span className="font-mono tabular-nums text-ink-secondary">
                    {(entry.prob * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="h-2 bg-surface-muted rounded overflow-hidden">
                  <div
                    className={`h-full ${i === 0 ? 'bg-accent' : 'bg-line-strong'}`}
                    style={{ width: `${Math.round(entry.prob * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div className="pt-3 border-t border-line flex flex-wrap gap-x-6 gap-y-2 text-xs text-ink-secondary">
            <span>
              <strong className="text-ink">Cluster:</strong>{' '}
              <span className="font-mono">{sample.cluster_id}</span>
            </span>
            <span>
              <strong className="text-ink">Taxonomy Tag:</strong>{' '}
              <span className="font-mono">{sample.cluster_novelty_type}</span>
            </span>
            <span>
              <strong className="text-ink">Stability:</strong>{' '}
              <span className="font-mono tabular-nums">
                {sample.cluster_stability > 0 ? sample.cluster_stability.toFixed(2) : '—'}
              </span>
            </span>
            <span>
              <strong className="text-ink">Priority:</strong>{' '}
              <span className="font-mono tabular-nums">{sample.priority_score.toFixed(3)}</span>
            </span>
          </div>
        </div>

        {/* Ecological Habitat Plausibility Panel */}
        <div className="bg-surface border border-line rounded-md p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-ink">Ecological Habitat Plausibility</h2>
            <span className={`text-xs font-mono tabular-nums font-semibold ${sample.eco_plausibility < 0.18 ? 'text-amber' : 'text-accent'}`}>
              P(habitat | taxon) = {sample.eco_plausibility.toFixed(2)}
            </span>
          </div>
          <p className="text-xs text-ink-muted">
            Expected habitat distribution for <span className="text-ink font-medium">{refSpeciesForHabitat}</span> vs observed site{' '}
            <span className="font-mono text-ink">{ev.habitat ?? 'missing'}</span>.
          </p>

          <div className="space-y-2.5">
            {Object.entries(habitatPriors).map(([hab, prior]) => {
              const isObserved = hab === ev.habitat;
              return (
                <div key={hab} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className={isObserved ? 'font-semibold text-ink' : 'text-ink-secondary'}>
                      {hab.replace(/_/g, ' ')} {isObserved ? '(observed)' : ''}
                    </span>
                    <span className="font-mono tabular-nums text-ink-secondary">
                      {(prior * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div className="h-2 bg-surface-muted rounded overflow-hidden">
                    <div
                      className={`h-full ${
                        isObserved
                          ? prior < 0.18
                            ? 'bg-amber'
                            : 'bg-accent'
                          : 'bg-line-strong'
                      }`}
                      style={{ width: `${Math.round(prior * 100)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
