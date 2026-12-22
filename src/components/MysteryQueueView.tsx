import React, { useMemo, useState } from 'react';
import { ArrowUpRight, Search } from 'lucide-react';
import { PredictionRow, ReplayMode, TriageStatus } from '../types/mission02';

interface MysteryQueueViewProps {
  rows: PredictionRow[];
  clusterCount: number;
  sourceLabel: string;
  isRealUpload: boolean;
  replayMode: ReplayMode;
  onReplayModeChange: (mode: ReplayMode) => void;
  onSelectSample: (sampleId: string) => void;
  onJumpToDemo: (story: 'known_win' | 'conflict_catch' | 'novel_cluster' | 'noise_scrub') => void;
  onOpenUpload: () => void;
}

const TRIAGE_LABEL: Record<TriageStatus, { label: string; glyph: string; tone: string }> = {
  UNKNOWN_CLUSTER: { label: 'Unknown Cluster', glyph: '◆', tone: 'text-crimson' },
  REVIEW_CONFLICT_OR_LOW_CONF: { label: 'Review / Conflict', glyph: '▲', tone: 'text-amber' },
  KNOWN_SPECIES: { label: 'Known Species', glyph: '●', tone: 'text-accent' },
  ENVIRONMENTAL_NOISE: { label: 'Env Noise', glyph: '×', tone: 'text-slate-blue' },
};

const FILTER_OPTIONS: { key: 'ALL' | TriageStatus; label: string }[] = [
  { key: 'ALL', label: 'All Records' },
  { key: 'UNKNOWN_CLUSTER', label: 'Unknown' },
  { key: 'REVIEW_CONFLICT_OR_LOW_CONF', label: 'Conflicts' },
  { key: 'KNOWN_SPECIES', label: 'Known' },
  { key: 'ENVIRONMENTAL_NOISE', label: 'Noise' },
];

export const MysteryQueueView: React.FC<MysteryQueueViewProps> = ({
  rows,
  clusterCount,
  sourceLabel,
  isRealUpload,
  replayMode,
  onReplayModeChange,
  onSelectSample,
  onJumpToDemo,
  onOpenUpload,
}) => {
  const [filter, setFilter] = useState<'ALL' | TriageStatus>('ALL');
  const [query, setQuery] = useState('');
  const [onlyHighPriority, setOnlyHighPriority] = useState(false);

  const counts = useMemo(() => {
    const map = {
      UNKNOWN_CLUSTER: 0,
      REVIEW_CONFLICT_OR_LOW_CONF: 0,
      KNOWN_SPECIES: 0,
      ENVIRONMENTAL_NOISE: 0,
    };
    rows.forEach((r) => {
      map[r.triage_status] += 1;
    });
    return map;
  }, [rows]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return rows.filter((r) => {
      if (filter !== 'ALL' && r.triage_status !== filter) return false;
      if (onlyHighPriority && r.priority_score < 0.7) return false;
      if (
        q &&
        !r.sample_id.toLowerCase().includes(q) &&
        !r.predicted_species.toLowerCase().includes(q) &&
        !r.cluster_id.toLowerCase().includes(q) &&
        !r.explanation_1line.toLowerCase().includes(q) &&
        !r.evidence.common_name.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [rows, filter, query, onlyHighPriority]);

  return (
    <div className="space-y-6">
      {/* Intro & Live Fallback Toolbar */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-line pb-5">
        <div className="max-w-3xl pl-4 border-l-2 border-accent">
          <p className="text-xs font-mono text-ink-muted mb-1">
            {sourceLabel} · {rows.length} rows
          </p>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink text-balance">
            Mystery &amp; Priority Triage Queue
          </h1>
          <p className="text-sm text-ink-secondary mt-2 leading-relaxed">
            <span className="font-semibold text-ink">Kurinji AI</span> transforms noisy Nilgiri cloud-forest streams into auditable biodiversity discovery — fusing{' '}
            <span className="font-medium text-accent">SNR-gated PCEN/STFT bioacoustics</span>,{' '}
            <span className="font-medium text-slate-blue">Laplacian vision quality</span>, and{' '}
            <span className="font-medium text-amber">Bayesian habitat priors</span> through{' '}
            <span className="font-mono text-xs text-ink">CORAL-lite</span> residual debiasing,{' '}
            <span className="font-mono text-xs text-ink">Free-Energy + k-NN</span> open-set scoring, and{' '}
            <span className="font-medium text-crimson">hard 4-way abstention</span> before{' '}
            <span className="font-mono text-xs text-ink">bootstrap-verified</span> cosine graph clustering.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <span className="text-xs text-ink-muted mr-1">Dataset mode</span>
          <div className="inline-flex items-center p-1 bg-surface-muted rounded-md border border-line">
            {(
              [
                { id: 'snapshot', label: 'Cached Snapshot' },
                { id: 'stress_minus5db', label: 'Stress -5 dB' },
                { id: 'real_drop_audit', label: 'Real Drop Sim' },
              ] as { id: ReplayMode; label: string }[]
            ).map((opt) => (
              <button
                key={opt.id}
                onClick={() => onReplayModeChange(opt.id)}
                className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  replayMode === opt.id
                    ? 'bg-surface text-ink border border-line'
                    : 'text-ink-secondary hover:text-ink'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* 4-Column Full-Width KPI Summary Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-surface border border-line rounded-md p-4">
          <p className="text-xs text-ink-muted">Unknown Cluster Candidates</p>
          <p className="text-3xl font-mono font-semibold tabular-nums text-crimson mt-1">
            {counts.UNKNOWN_CLUSTER}
            <span className="text-xs font-normal text-ink-muted ml-1.5">of {rows.length}</span>
          </p>
          <p className="text-xs text-ink-secondary mt-1">
            {clusterCount} debiased cluster{clusterCount === 1 ? '' : 's'} discovered
          </p>
        </div>
        <div className="bg-surface border border-line rounded-md p-4">
          <p className="text-xs text-ink-muted">Conflicts &amp; Low Confidence</p>
          <p className="text-3xl font-mono font-semibold tabular-nums text-amber mt-1">
            {counts.REVIEW_CONFLICT_OR_LOW_CONF}
            <span className="text-xs font-normal text-ink-muted ml-1.5">flagged</span>
          </p>
          <p className="text-xs text-ink-secondary mt-1">Audio/image &amp; habitat mismatches held</p>
        </div>
        <div className="bg-surface border border-line rounded-md p-4">
          <p className="text-xs text-ink-muted">Verified Known Species</p>
          <p className="text-3xl font-mono font-semibold tabular-nums text-accent mt-1">
            {counts.KNOWN_SPECIES}
            <span className="text-xs font-normal text-ink-muted ml-1.5">records</span>
          </p>
          <p className="text-xs text-ink-secondary mt-1">Calibrated conf ≥ 0.65 · auto OOD gate</p>
        </div>
        <div className="bg-surface border border-line rounded-md p-4">
          <p className="text-xs text-ink-muted">Environmental Noise Scrubbed</p>
          <p className="text-3xl font-mono font-semibold tabular-nums text-slate-blue mt-1">
            {counts.ENVIRONMENTAL_NOISE}
            <span className="text-xs font-normal text-ink-muted ml-1.5">excluded</span>
          </p>
          <p className="text-xs text-ink-secondary mt-1">Blocked rain/strap misfires pre-cluster</p>
        </div>
      </div>

      {/* Quick-Jump Walkthrough or Real Upload Status Banner */}
      {isRealUpload ? (
        <div className="bg-surface border border-line rounded-md px-4 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="text-xs text-ink-secondary">
            <span className="font-semibold text-accent">Live Upload Active:</span> Showing real ML pipeline outputs computed directly from your uploaded data.
          </div>
          <button
            onClick={onOpenUpload}
            className="px-3 py-1.5 text-xs font-medium bg-surface-muted hover:bg-line text-ink rounded transition-colors whitespace-nowrap shrink-0"
          >
            Re-tune or Upload More Data
          </button>
        </div>
      ) : (
        <div className="bg-surface border border-line rounded-md px-4 py-3 flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div className="text-xs text-ink-secondary">
            <span className="font-semibold text-ink">Benchmark Replay Exemplars:</span>{' '}
            Inspect verified pipeline outputs or{' '}
            <button onClick={onOpenUpload} className="underline text-accent hover:text-accent-hover font-medium">
              upload your own data
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => onJumpToDemo('known_win')}
              className="px-3 py-1.5 text-xs font-medium bg-surface-muted hover:bg-line text-ink rounded transition-colors whitespace-nowrap shrink-0"
            >
              1. Known Win (UPL_0040)
            </button>
            <button
              onClick={() => onJumpToDemo('conflict_catch')}
              className="px-3 py-1.5 text-xs font-medium bg-surface-muted hover:bg-line text-ink rounded transition-colors whitespace-nowrap shrink-0"
            >
              2. Conflict Catch (UPL_0063)
            </button>
            <button
              onClick={() => onJumpToDemo('noise_scrub')}
              className="px-3 py-1.5 text-xs font-medium bg-surface-muted hover:bg-line text-ink rounded transition-colors whitespace-nowrap shrink-0"
            >
              3. Noise Scrub (UPL_0095)
            </button>
            <button
              onClick={() => onJumpToDemo('novel_cluster')}
              className="px-3 py-1.5 text-xs font-medium bg-accent text-white hover:bg-accent-hover rounded transition-colors whitespace-nowrap shrink-0"
            >
              4. Novel Cluster (UPL_0083)
            </button>
          </div>
      </div>
      )}

      {/* Table Filter Bar */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1 p-1 bg-surface-muted border border-line rounded-md">
          {FILTER_OPTIONS.map((opt) => (
            <button
              key={opt.key}
              onClick={() => setFilter(opt.key)}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                filter === opt.key
                  ? 'bg-surface text-ink border border-line'
                  : 'text-ink-secondary hover:text-ink'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-3">
          <label className="inline-flex items-center gap-2 text-xs text-ink-secondary select-none cursor-pointer whitespace-nowrap">
            <input
              type="checkbox"
              checked={onlyHighPriority}
              onChange={(e) => setOnlyHighPriority(e.target.checked)}
              className="accent-accent"
            />
            Priority ≥ 0.70
          </label>
          <div className="relative w-full sm:w-64">
            <Search className="w-3.5 h-3.5 text-ink-muted absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search ID, species, cluster..."
              className="w-full pl-8 pr-3 py-1.5 text-xs bg-surface border border-line rounded-md text-ink placeholder:text-ink-muted focus:outline-none focus:border-accent"
            />
          </div>
        </div>
      </div>

      {/* Ranked Queue Table */}
      <div className="bg-surface border border-line rounded-md overflow-hidden">
        <div className="overflow-x-auto thin-scroll">
          <table className="w-full text-left border-collapse min-w-[920px]">
            <thead>
              <tr className="border-b border-line bg-surface-muted/60 text-xs font-medium text-ink-secondary">
                <th className="py-2.5 px-4">Sample</th>
                <th className="py-2.5 px-3">Triage Status</th>
                <th className="py-2.5 px-3">Predicted / Cluster</th>
                <th className="py-2.5 px-3 text-right">Priority</th>
                <th className="py-2.5 px-3 text-right">Conf</th>
                <th className="py-2.5 px-3 text-right">OOD</th>
                <th className="py-2.5 px-3 text-right">SNR / Blur</th>
                <th className="py-2.5 px-4">Scientific Rationale</th>
                <th className="py-2.5 px-3"></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line text-sm">
              {filtered.length === 0 ? (
                <tr>
                  <td colSpan={9} className="py-10 text-center text-sm text-ink-muted">
                    No records match the current filter criteria.
                  </td>
                </tr>
              ) : (
                filtered.map((row) => {
                  const tMeta = TRIAGE_LABEL[row.triage_status];
                  const modal = [
                    row.audio_present ? 'A' : '–',
                    row.image_present ? 'V' : '–',
                    row.meta_present ? 'M' : '–',
                  ].join('');
                  return (
                    <tr
                      key={row.sample_id}
                      onClick={() => onSelectSample(row.sample_id)}
                      className="hover:bg-surface-muted/50 transition-colors cursor-pointer group"
                    >
                      <td className="py-3 px-4 font-mono text-xs tabular-nums whitespace-nowrap">
                        <div className="font-semibold text-ink">{row.sample_id}</div>
                        <div className="text-ink-muted">
                          {modal} · {row.evidence.recorder_id.replace('REC_NILGIRI_', 'R')}
                        </div>
                      </td>
                      <td className="py-3 px-3 whitespace-nowrap">
                        <span className={`text-xs font-medium ${tMeta.tone}`}>
                          {tMeta.glyph} {tMeta.label}
                        </span>
                        {row.conflict_flag && row.conflict_type !== 'NONE' && (
                          <div className="text-[11px] font-mono text-ink-muted mt-0.5">
                            {row.conflict_type}
                          </div>
                        )}
                      </td>
                      <td className="py-3 px-3 whitespace-nowrap">
                        <div className="text-xs font-medium text-ink">
                          {row.cluster_id !== 'NONE'
                            ? `${row.cluster_id} · ${row.evidence.common_name}`
                            : row.predicted_species}
                        </div>
                        <div className="text-[11px] text-ink-muted">
                          {row.cluster_id !== 'NONE'
                            ? row.cluster_novelty_type.toLowerCase().replace(/_/g, ' ')
                            : row.evidence.common_name}
                        </div>
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-xs font-semibold tabular-nums text-ink whitespace-nowrap">
                        {row.priority_score.toFixed(3)}
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-xs tabular-nums text-ink-secondary whitespace-nowrap">
                        {(row.cal_confidence * 100).toFixed(1)}%
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-xs tabular-nums text-ink-secondary whitespace-nowrap">
                        {row.ood_score.toFixed(2)}
                      </td>
                      <td className="py-3 px-3 text-right font-mono text-xs tabular-nums text-ink-secondary whitespace-nowrap">
                        {row.snr_db >= 0 ? '+' : ''}
                        {row.snr_db.toFixed(1)} dB · {row.image_present ? row.blur_score.toFixed(2) : '—'}
                      </td>
                      <td className="py-3 px-4 text-xs text-ink-secondary max-w-md">
                        <p className="line-clamp-2 leading-relaxed">{row.explanation_1line}</p>
                      </td>
                      <td className="py-3 px-3 text-right">
                        <ArrowUpRight className="w-4 h-4 text-ink-muted group-hover:text-accent inline-block transition-colors" />
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
        <div className="px-4 py-2.5 border-t border-line bg-surface-muted/40 flex items-center justify-between text-xs text-ink-muted font-mono tabular-nums">
          <span>Showing {filtered.length} of {rows.length} rows</span>
          <span>Strict 22-column output contract verified</span>
        </div>
      </div>
    </div>
  );
};
