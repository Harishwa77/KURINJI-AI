import React, { useMemo, useState } from 'react';
import { ArrowUpRight } from 'lucide-react';
import { CalibrationSummary, ClusterSummary, PredictionRow } from '../types/mission02';

interface ClusterMapViewProps {
  rows: PredictionRow[];
  clusters: ClusterSummary[];
  calibration?: CalibrationSummary | null;
  onSelectSample: (sampleId: string) => void;
  onOpenUpload: () => void;
}

const PALETTE = ['#A82039', '#A65E07', '#28567D', '#6D28D9', '#0F766E', '#B45309'];

const getClusterColor = (cid: string, clusters: ClusterSummary[]) => {
  const idx = clusters.findIndex((c) => c.cluster_id === cid);
  if (idx >= 0) return PALETTE[idx % PALETTE.length];
  return '#66736E';
};

export const ClusterMapView: React.FC<ClusterMapViewProps> = ({
  rows,
  clusters,
  calibration,
  onSelectSample,
  onOpenUpload,
}) => {
  const [debiased, setDebiased] = useState(true);
  const [minStability, setMinStability] = useState(0.5);
  const [minRecurrence, setMinRecurrence] = useState(1);
  const [activeClusterId, setActiveClusterId] = useState<string>('ALL');
  const [hovered, setHovered] = useState<PredictionRow | null>(null);

  const visibleClusters = useMemo(
    () =>
      clusters.filter(
        (c) => c.stability >= minStability && c.recurrence_days >= minRecurrence
      ),
    [clusters, minStability, minRecurrence]
  );

  const visibleIds = useMemo(
    () => new Set(visibleClusters.map((c) => c.cluster_id)),
    [visibleClusters]
  );

  const plottedRows = useMemo(() => {
    return rows.filter((r) => {
      if (r.triage_status === 'ENVIRONMENTAL_NOISE') return false;
      if (activeClusterId !== 'ALL') {
        return r.cluster_id === activeClusterId || r.triage_status === 'KNOWN_SPECIES';
      }
      return true;
    });
  }, [rows, activeClusterId]);

  // Compute dynamic halo centroids from active rows in debiased space
  const clusterHalos = useMemo(() => {
    return visibleClusters.map((c, idx) => {
      const mems = rows.filter((r) => r.cluster_id === c.cluster_id);
      const cx =
        c.centroid?.[0] ??
        (mems.length > 0
          ? mems.reduce((a, m) => a + m.evidence.proj_debiased[0], 0) / mems.length
          : 0);
      const cy =
        c.centroid?.[1] ??
        (mems.length > 0
          ? mems.reduce((a, m) => a + m.evidence.proj_debiased[1], 0) / mems.length
          : 0);
      return { id: c.cluster_id, cx, cy, r: Math.max(40, Math.min(68, 34 + mems.length * 3)), color: PALETTE[idx % PALETTE.length] };
    });
  }, [visibleClusters, rows]);

  // SVG plot geometry
  const width = 760;
  const height = 430;
  const pad = 42;
  const toX = (v: number) => pad + ((v + 1) / 2) * (width - pad * 2);
  const toY = (v: number) => pad + ((1 - v) / 2) * (height - pad * 2);

  if (rows.length === 0) {
    return (
      <div className="bg-surface border border-line rounded-md p-12 text-center space-y-4">
        <p className="text-xs font-mono text-ink-muted">No Clusters Computed</p>
        <h1 className="text-2xl font-semibold tracking-tight text-ink">
          Upload data to map unknown species clusters
        </h1>
        <p className="text-sm text-ink-secondary max-w-lg mx-auto leading-relaxed">
          Residual CORAL-lite debiasing, 2D PCA projections, average-linkage cosine graph clusters, and bootstrap stability scores compute directly from your uploaded data.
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

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-line pb-5">
        <div className="max-w-2xl">
          <p className="text-xs font-mono text-ink-muted mb-1">
            Pre-cluster scrubbed manifold · L2 normalized · Cosine graph clustering · 2D PCA projection
          </p>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
            Cluster Intelligence Map
          </h1>
          <p className="text-sm text-ink-secondary mt-1.5 leading-relaxed">
            Toggle between raw recorder-biased embeddings and CORAL-debiased coordinates to verify unknown clusters represent real taxa rather than microphone or lighting shifts.
          </p>
        </div>

        <div className="inline-flex items-center p-1 bg-surface-muted border border-line rounded-md shrink-0">
          <button
            onClick={() => setDebiased(false)}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              !debiased ? 'bg-surface text-ink border border-line' : 'text-ink-secondary hover:text-ink'
            }`}
          >
            Raw (Mic-Biased)
          </button>
          <button
            onClick={() => setDebiased(true)}
            className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
              debiased ? 'bg-surface text-ink border border-line' : 'text-ink-secondary hover:text-ink'
            }`}
          >
            CORAL-Debiased
          </button>
        </div>
      </div>

      {/* Main Split: Projection Canvas + Cluster Controls */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-8 bg-surface border border-line rounded-md p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex flex-wrap items-center gap-4 text-ink-secondary">
              {clusters.slice(0, 4).map((c, idx) => (
                <span key={c.cluster_id} className="inline-flex items-center gap-1.5">
                  <span
                    className="w-2.5 h-2.5 rounded-full inline-block"
                    style={{ backgroundColor: PALETTE[idx % PALETTE.length] }}
                  />
                  {c.cluster_id} ({c.size})
                </span>
              ))}
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-full bg-accent/60 inline-block" /> Known Taxa
              </span>
            </div>
            <span className="font-mono text-ink-muted">
              {debiased ? 'Noise scrubbed · Recorder shift removed' : 'Unscrubbed projection'}
            </span>
          </div>

          <div className="relative bg-canvas border border-line rounded-md overflow-hidden">
            <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto block">
              {/* Coordinate Grid */}
              {[-0.5, 0, 0.5].map((tick) => (
                <g key={tick}>
                  <line
                    x1={toX(tick)}
                    y1={pad}
                    x2={toX(tick)}
                    y2={height - pad}
                    stroke="#DCE2DC"
                    strokeDasharray={tick === 0 ? 'none' : '3 3'}
                  />
                  <line
                    x1={pad}
                    y1={toY(tick)}
                    x2={width - pad}
                    y2={toY(tick)}
                    stroke="#DCE2DC"
                    strokeDasharray={tick === 0 ? 'none' : '3 3'}
                  />
                </g>
              ))}

              {/* Dynamic cluster halos in debiased mode */}
              {debiased &&
                clusterHalos.map((h) => (
                  <g key={h.id}>
                    <circle
                      cx={toX(h.cx)}
                      cy={toY(h.cy)}
                      r={h.r}
                      fill={h.color}
                      fillOpacity={0.07}
                      stroke={h.color}
                      strokeOpacity={0.35}
                      strokeDasharray="4 4"
                    />
                    <text
                      x={toX(h.cx)}
                      y={toY(h.cy) - h.r - 8}
                      textAnchor="middle"
                      className="font-mono"
                      fontSize="11"
                      fontWeight="600"
                      fill={h.color}
                    >
                      {h.id}
                    </text>
                  </g>
                ))}

              {/* Data Points */}
              {plottedRows.map((row) => {
                const [px, py] = debiased ? row.evidence.proj_debiased : row.evidence.proj_raw;
                const isMedoid = row.evidence.cluster_role === 'medoid';
                const isBoundary = row.evidence.cluster_role === 'boundary';
                const isKnown = row.triage_status === 'KNOWN_SPECIES';
                const fill =
                  row.cluster_id !== 'NONE' && row.cluster_id !== 'SINGLETON'
                    ? getClusterColor(row.cluster_id, clusters)
                    : isKnown
                    ? '#0E6F64'
                    : '#9FA9A0';
                const dimmed =
                  row.cluster_id !== 'NONE' &&
                  row.cluster_id !== 'SINGLETON' &&
                  !visibleIds.has(row.cluster_id);

                return (
                  <g
                    key={row.sample_id}
                    onMouseEnter={() => setHovered(row)}
                    onMouseLeave={() => setHovered(null)}
                    onClick={() => onSelectSample(row.sample_id)}
                    className="cursor-pointer"
                    style={{
                      transform: `translate(${toX(px)}px, ${toY(py)}px)`,
                      transition: 'transform 450ms cubic-bezier(0.16, 1, 0.3, 1), opacity 200ms ease',
                      opacity: dimmed ? 0.2 : 1,
                    }}
                  >
                    <circle
                      r={isMedoid ? 8 : isBoundary ? 6.5 : isKnown ? 4.5 : 5}
                      fill={fill}
                      fillOpacity={isKnown ? 0.45 : isBoundary ? 0.3 : 0.92}
                      stroke={isMedoid ? '#131B18' : fill}
                      strokeWidth={isMedoid ? 2 : isBoundary ? 2 : 1}
                    />
                  </g>
                );
              })}

              <text x={width / 2} y={height - 12} textAnchor="middle" fontSize="11" fill="#66736E" className="font-mono">
                PCA Axis 1 (visualization only — clustering runs in L2-normalized multimodal hypersphere)
              </text>
            </svg>

            {hovered && (
              <div className="absolute bottom-3 left-3 bg-surface/95 border border-line rounded px-3 py-2 text-xs pointer-events-none">
                <div className="font-mono font-semibold text-ink">
                  {hovered.sample_id} · {hovered.cluster_id !== 'NONE' ? hovered.cluster_id : 'Known'}
                  {hovered.evidence.cluster_role ? ` (${hovered.evidence.cluster_role})` : ''}
                </div>
                <div className="text-ink-secondary mt-0.5">
                  {hovered.evidence.common_name} · {hovered.evidence.recorder_id} · Novelty {hovered.novelty_score.toFixed(2)}
                </div>
              </div>
            )}
          </div>
          <p className="text-xs text-ink-muted">
            Large outlined rings mark <strong className="text-ink">medoids</strong> (cluster centers); hollow rings mark <strong className="text-ink">boundary exemplars</strong> closest to known taxa. Click any node to open Evidence Inspector.
          </p>
        </div>

        {/* Filter Controls & Pattern Stats */}
        <div className="lg:col-span-4 bg-surface border border-line rounded-md p-5 space-y-5">
          <div>
            <h2 className="text-sm font-semibold text-ink">Cluster Filters</h2>
            <p className="text-xs text-ink-muted mt-0.5">Filter candidate taxa by bootstrap stability and temporal recurrence.</p>
          </div>

          <div className="space-y-4">
            <label className="block space-y-1.5">
              <div className="flex justify-between text-xs">
                <span className="text-ink-secondary">Min Bootstrap Stability</span>
                <span className="font-mono tabular-nums text-ink font-medium">{minStability.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.5}
                max={0.9}
                step={0.05}
                value={minStability}
                onChange={(e) => setMinStability(Number(e.target.value))}
                className="w-full accent-accent"
              />
            </label>

            <label className="block space-y-1.5">
              <div className="flex justify-between text-xs">
                <span className="text-ink-secondary">Min Recurrence Days</span>
                <span className="font-mono tabular-nums text-ink font-medium">{minRecurrence} days</span>
              </div>
              <input
                type="range"
                min={1}
                max={5}
                step={1}
                value={minRecurrence}
                onChange={(e) => setMinRecurrence(Number(e.target.value))}
                className="w-full accent-accent"
              />
            </label>

            <div className="space-y-1.5">
              <span className="text-xs text-ink-secondary block">Focus Cluster</span>
              <div className="grid grid-cols-2 gap-1.5">
                {['ALL', ...clusters.map((c) => c.cluster_id)].map((cid) => (
                  <button
                    key={cid}
                    onClick={() => setActiveClusterId(cid)}
                    className={`px-2.5 py-1.5 text-xs font-mono rounded border transition-colors ${
                      activeClusterId === cid
                        ? 'bg-accent text-white border-accent'
                        : 'bg-surface-muted text-ink border-line hover:bg-line'
                    }`}
                  >
                    {cid}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="pt-4 border-t border-line space-y-2 text-xs text-ink-secondary">
            <div className="flex justify-between">
              <span>Debiasing method</span>
              <span className="font-mono text-ink">Residual CORAL-lite (0.82)</span>
            </div>
            <div className="flex justify-between">
              <span>Clustering graph</span>
              <span className="font-mono text-ink">
                Avg-link cosine · θ={(calibration?.cosine_edge_threshold ?? 0.56).toFixed(2)}
              </span>
            </div>
            <div className="flex justify-between">
              <span>Bootstrap resamples</span>
              <span className="font-mono tabular-nums text-ink">20 × 80% subsample</span>
            </div>
            <div className="flex justify-between">
              <span>Pre-scrubbed noise</span>
              <span className="font-mono tabular-nums text-ink">Excluded before graph</span>
            </div>
          </div>
        </div>
      </div>

      {/* Medoid Gallery Cards */}
      <div className={`grid grid-cols-1 gap-5 ${visibleClusters.length <= 2 ? 'md:grid-cols-2' : 'md:grid-cols-3'}`}>
        {visibleClusters.map((c) => (
          <div key={c.cluster_id} className="bg-surface border border-line rounded-md overflow-hidden flex flex-col">
            <div className="aspect-[16/10] bg-surface-muted border-b border-line relative overflow-hidden">
              {c.image_url ? (
                <img
                  src={c.image_url}
                  alt={`Medoid exemplar for ${c.cluster_id}`}
                  referrerPolicy="no-referrer"
                  className="w-full h-full object-cover"
                />
              ) : (
                <div className="w-full h-full flex flex-col items-center justify-center p-5 text-center">
                  <span className="text-xs font-mono text-ink-muted">
                    {c.cross_modal_rate > 0 ? 'MULTIMODAL EMBEDDING CLUSTER' : 'AUDIO-ONLY CLUSTER'}
                  </span>
                  <span className="text-sm font-semibold text-ink mt-1">
                    {c.dominant_habitat.replace(/_/g, ' ')} · {c.acoustic_signature}
                  </span>
                  <span className="text-xs text-ink-secondary mt-1">
                    {c.cross_modal_rate > 0
                      ? `${(c.cross_modal_rate * 100).toFixed(0)}% cross-modal audio + vision vectors (no raw JPG attached)`
                      : 'No paired camera-trap frame yet'}
                  </span>
                </div>
              )}
            </div>
            <div className="p-4 flex-1 flex flex-col justify-between gap-4">
              <div>
                <div className="flex items-center justify-between text-xs font-mono text-ink-muted mb-1">
                  <span className="font-semibold text-ink">{c.cluster_id}</span>
                  <span>n={c.size} · {c.recurrence_days}d recur</span>
                </div>
                <div className="text-xs font-medium text-crimson mb-2">
                  {c.novelty_type.replace(/_/g, ' ')}
                </div>
                <p className="text-xs text-ink-secondary leading-relaxed">{c.summary}</p>
              </div>
              <div className="space-y-2 pt-3 border-t border-line">
                <div className="grid grid-cols-3 gap-2 text-[11px] font-mono tabular-nums">
                  <div>
                    <span className="text-ink-muted block">Stability</span>
                    <span className="text-ink font-semibold">{c.stability.toFixed(2)}</span>
                  </div>
                  <div>
                    <span className="text-ink-muted block">Known Sim</span>
                    <span className="text-ink font-semibold">{c.max_known_similarity.toFixed(2)}</span>
                  </div>
                  <div>
                    <span className="text-ink-muted block">Cross-Modal</span>
                    <span className="text-ink font-semibold">{(c.cross_modal_rate * 100).toFixed(0)}%</span>
                  </div>
                </div>
                <div className="flex items-center gap-2 pt-1">
                  <button
                    onClick={() => onSelectSample(c.medoid_sample_id)}
                    className="flex-1 inline-flex items-center justify-center gap-1 px-2.5 py-1.5 text-xs font-medium bg-surface-muted hover:bg-line text-ink rounded transition-colors"
                  >
                    Medoid ({c.medoid_sample_id})
                    <ArrowUpRight className="w-3 h-3" />
                  </button>
                  <button
                    onClick={() => onSelectSample(c.boundary_sample_id)}
                    className="flex-1 px-2.5 py-1.5 text-xs font-medium border border-line hover:bg-surface-muted text-ink-secondary hover:text-ink rounded transition-colors"
                  >
                    Boundary ({c.boundary_sample_id})
                  </button>
                </div>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
