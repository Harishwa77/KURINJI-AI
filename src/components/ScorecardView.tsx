import React, { useMemo } from 'react';
import { CalibrationSummary, PredictionRow, RocPoint, ScorecardRow } from '../types/mission02';

interface ScorecardViewProps {
  rows: PredictionRow[];
  scorecard: ScorecardRow[];
  rocPoints: RocPoint[];
  calibration: CalibrationSummary | null;
  sourceLabel: string;
  isRealUpload: boolean;
  onOpenUpload: () => void;
}

export const ScorecardView: React.FC<ScorecardViewProps> = ({
  rows,
  scorecard,
  rocPoints,
  calibration,
  sourceLabel,
  isRealUpload,
  onOpenUpload,
}) => {
  const validAurocs = scorecard.map((r) => r.auroc).filter((v): v is number => v !== null);
  const validFprs = scorecard.map((r) => r.fpr95).filter((v): v is number => v !== null);
  const validStabs = scorecard
    .map((r) => r.cluster_stability)
    .filter((v): v is number => v !== null);

  const meanAuroc =
    validAurocs.length > 0 ? validAurocs.reduce((a, b) => a + b, 0) / validAurocs.length : null;
  const meanFpr95 =
    validFprs.length > 0 ? validFprs.reduce((a, b) => a + b, 0) / validFprs.length : null;
  const meanAbstain =
    scorecard.length > 0
      ? scorecard.reduce((acc, r) => acc + r.abstention_accuracy, 0) / scorecard.length
      : null;
  const meanStab =
    validStabs.length > 0 ? validStabs.reduce((a, b) => a + b, 0) / validStabs.length : null;

  // Live biodiversity trends & ecological correlation analytics (PS2 §4F & §5.5)
  const ecoStats = useMemo(() => {
    const habMap = new Map<
      string,
      { total: number; known: number; unknown: number; review: number; noise: number; species: Set<string> }
    >();
    const stationMap = new Map<
      string,
      { total: number; snrSum: number; unknown: number; review: number; noise: number }
    >();
    const knownCounts = new Map<string, number>();
    const days = new Set<string>();
    let completeAVM = 0;
    let audioOnly = 0;
    let visionOnly = 0;
    let missingMeta = 0;
    let knownSnrSum = 0;
    let knownSnrN = 0;
    let noiseSnrSum = 0;
    let noiseSnrN = 0;

    for (const r of rows) {
      const hab = r.evidence.habitat || 'unspecified';
      if (!habMap.has(hab)) {
        habMap.set(hab, { total: 0, known: 0, unknown: 0, review: 0, noise: 0, species: new Set() });
      }
      const h = habMap.get(hab)!;
      h.total++;
      if (r.triage_status === 'KNOWN_SPECIES') {
        h.known++;
        h.species.add(r.predicted_species);
        knownCounts.set(r.predicted_species, (knownCounts.get(r.predicted_species) ?? 0) + 1);
      } else if (r.triage_status === 'UNKNOWN_CLUSTER') {
        h.unknown++;
      } else if (r.triage_status === 'REVIEW_CONFLICT_OR_LOW_CONF') {
        h.review++;
      } else {
        h.noise++;
      }

      const st = r.evidence.recorder_id || 'unknown';
      if (!stationMap.has(st)) {
        stationMap.set(st, { total: 0, snrSum: 0, unknown: 0, review: 0, noise: 0 });
      }
      const s = stationMap.get(st)!;
      s.total++;
      s.snrSum += r.snr_db;
      if (r.triage_status === 'UNKNOWN_CLUSTER') s.unknown++;
      if (r.triage_status === 'REVIEW_CONFLICT_OR_LOW_CONF') s.review++;
      if (r.triage_status === 'ENVIRONMENTAL_NOISE') s.noise++;

      if (r.evidence.captured_at) days.add(r.evidence.captured_at.slice(0, 10));
      if (r.audio_present && r.image_present && r.meta_present) completeAVM++;
      else if (r.audio_present && !r.image_present) audioOnly++;
      else if (!r.audio_present && r.image_present) visionOnly++;
      if (!r.meta_present) missingMeta++;

      if (r.triage_status === 'KNOWN_SPECIES' && r.audio_present) {
        knownSnrSum += r.snr_db;
        knownSnrN++;
      } else if (r.triage_status === 'ENVIRONMENTAL_NOISE') {
        noiseSnrSum += r.snr_db;
        noiseSnrN++;
      }
    }

    const totalKnown = Array.from(knownCounts.values()).reduce((a, b) => a + b, 0);
    let shannon = 0;
    if (totalKnown > 0) {
      knownCounts.forEach((c) => {
        const p = c / totalKnown;
        shannon -= p * Math.log(p);
      });
    }

    const habitats = Array.from(habMap.entries())
      .map(([name, d]) => ({ name, ...d, richness: d.species.size }))
      .sort((a, b) => b.total - a.total);
    const stations = Array.from(stationMap.entries())
      .map(([id, d]) => ({ id, ...d, meanSnr: d.snrSum / Math.max(1, d.total) }))
      .sort((a, b) => b.total - a.total);

    return {
      habitats,
      stations,
      shannon,
      richness: knownCounts.size,
      uniqueDays: days.size,
      completeAVM,
      audioOnly,
      visionOnly,
      missingMeta,
      meanKnownSnr: knownSnrN > 0 ? knownSnrSum / knownSnrN : null,
      meanNoiseSnr: noiseSnrN > 0 ? noiseSnrSum / noiseSnrN : null,
    };
  }, [rows]);

  // SVG ROC chart dimensions
  const w = 440;
  const h = 280;
  const padL = 44;
  const padB = 34;
  const padT = 16;
  const padR = 16;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const x = (fpr: number) => padL + fpr * plotW;
  const y = (tpr: number) => padT + (1 - tpr) * plotH;

  const fusionPath = rocPoints
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${x(p.fpr)} ${y(p.tpr_fusion)}`)
    .join(' ');
  const naivePath = rocPoints
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${x(p.fpr)} ${y(p.tpr_naive)}`)
    .join(' ');

  if (rows.length === 0) {
    return (
      <div className="bg-surface border border-line rounded-md p-12 text-center space-y-4">
        <p className="text-xs font-mono text-ink-muted">No Evaluation Data</p>
        <h1 className="text-2xl font-semibold tracking-tight text-ink">
          Upload data to compute scorecard &amp; biodiversity trends
        </h1>
        <p className="text-sm text-ink-secondary max-w-lg mx-auto leading-relaxed">
          Open-set AUROC, FPR@95TPR, calibration telemetry, habitat triage distributions, Shannon diversity, and station coverage compute live after running your dataset.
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
      <div className="border-b border-line pb-5 max-w-3xl">
        <p className="text-xs font-mono text-ink-muted mb-1">
          {sourceLabel} · {isRealUpload ? 'Computed live from uploaded run' : 'Live run metrics'}
        </p>
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
          Stress-Test Evaluation Scorecard
        </h1>
        <p className="text-sm text-ink-secondary mt-1.5 leading-relaxed">
          Evaluates open-set novelty detection, abstention accuracy, calibration error (ECE), and nuisance-free cluster stability across every split in the active dataset.
        </p>
      </div>

      {/* Headline Metrics */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-surface border border-line rounded-md p-4">
          <p className="text-xs text-ink-muted">Macro Open-Set AUROC</p>
          <p className="text-3xl font-mono font-semibold tabular-nums text-accent mt-1">
            {meanAuroc !== null ? meanAuroc.toFixed(3) : '—'}
          </p>
          <p className="text-xs text-ink-secondary mt-1">
            {meanAuroc !== null ? 'Energy + sub-center + k-NN' : 'Requires labeled unknown split'}
          </p>
        </div>
        <div className="bg-surface border border-line rounded-md p-4">
          <p className="text-xs text-ink-muted">Mean FPR @ 95% TPR</p>
          <p className="text-3xl font-mono font-semibold tabular-nums text-ink mt-1">
            {meanFpr95 !== null ? `${(meanFpr95 * 100).toFixed(1)}%` : '—'}
          </p>
          <p className="text-xs text-ink-secondary mt-1">Low false-novelty flooding</p>
        </div>
        <div className="bg-surface border border-line rounded-md p-4">
          <p className="text-xs text-ink-muted">Triage / Abstention Acc.</p>
          <p className="text-3xl font-mono font-semibold tabular-nums text-ink mt-1">
            {meanAbstain !== null ? `${(meanAbstain * 100).toFixed(1)}%` : '—'}
          </p>
          <p className="text-xs text-ink-secondary mt-1">
            Across {scorecard.length} evaluated split(s)
          </p>
        </div>
        <div className="bg-surface border border-line rounded-md p-4">
          <p className="text-xs text-ink-muted">Cluster Stability</p>
          <p className="text-3xl font-mono font-semibold tabular-nums text-ink mt-1">
            {meanStab !== null ? meanStab.toFixed(3) : '—'}
          </p>
          <p className="text-xs text-ink-secondary mt-1">Bootstrap co-clustering</p>
        </div>
      </div>

      {/* Main Split: Regime Table + ROC Curve Comparison */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-8 bg-surface border border-line rounded-md overflow-hidden">
          <div className="px-4 py-3 border-b border-line flex items-center justify-between">
            <h2 className="text-sm font-semibold text-ink">Regime / Split Breakdown</h2>
            <span className="text-xs font-mono text-ink-muted">
              {isRealUpload ? 'live upload metrics' : 'configs/mission02.yaml'}
            </span>
          </div>
          {scorecard.length === 0 ? (
            <div className="py-12 px-6 text-center text-xs text-ink-muted">
              No ground-truth evaluation splits present in this upload. Include a labeled <span className="font-mono">species_label</span> column (with <span className="font-mono">unknown_*</span> rows for held-out species) to compute AUROC, FPR@95TPR, and abstention accuracy.
            </div>
          ) : (
            <div className="overflow-x-auto thin-scroll">
              <table className="w-full text-left border-collapse min-w-[660px]">
                <thead>
                  <tr className="border-b border-line bg-surface-muted/60 text-xs font-medium text-ink-secondary">
                    <th className="py-2.5 px-4">Stress Regime / Split</th>
                    <th className="py-2.5 px-3 text-right">N</th>
                    <th className="py-2.5 px-3 text-right">AUROC</th>
                    <th className="py-2.5 px-3 text-right">FPR@95</th>
                    <th className="py-2.5 px-3 text-right">Abstention</th>
                    <th className="py-2.5 px-3 text-right">Stability</th>
                    <th className="py-2.5 px-4 text-right">Δ Baseline</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-line text-xs font-mono tabular-nums">
                  {scorecard.map((row) => (
                    <tr key={row.split_key} className="hover:bg-surface-muted/40">
                      <td className="py-3 px-4 font-sans text-xs font-medium text-ink">
                        {row.regime}
                      </td>
                      <td className="py-3 px-3 text-right text-ink-secondary">{row.n_samples}</td>
                      <td className="py-3 px-3 text-right font-semibold text-ink">
                        {row.auroc !== null ? row.auroc.toFixed(3) : '—'}
                      </td>
                      <td className="py-3 px-3 text-right text-ink-secondary">
                        {row.fpr95 !== null ? `${(row.fpr95 * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="py-3 px-3 text-right text-accent font-medium">
                        {(row.abstention_accuracy * 100).toFixed(1)}%
                      </td>
                      <td className="py-3 px-3 text-right text-ink-secondary">
                        {row.cluster_stability !== null ? row.cluster_stability.toFixed(2) : '—'}
                      </td>
                      <td
                        className={`py-3 px-4 text-right ${
                          row.delta_vs_baseline_auroc === 0 || row.delta_vs_baseline_auroc === null
                            ? 'text-ink-muted'
                            : row.delta_vs_baseline_auroc > 0
                            ? 'text-accent'
                            : 'text-amber'
                        }`}
                      >
                        {row.delta_vs_baseline_auroc === null
                          ? '—'
                          : row.delta_vs_baseline_auroc === 0
                          ? 'Baseline'
                          : `${row.delta_vs_baseline_auroc > 0 ? '+' : ''}${row.delta_vs_baseline_auroc.toFixed(3)}`}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Open-Set ROC Curve */}
        <div className="lg:col-span-4 bg-surface border border-line rounded-md p-5 space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-ink">Open-Set ROC Curve</h2>
            <p className="text-xs text-ink-muted mt-0.5">
              Multi-signal energy + sub-center + k-NN vs naive softmax MSP
            </p>
          </div>
          {rocPoints.length > 0 ? (
            <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-auto block border border-line rounded bg-canvas">
              {[0, 0.25, 0.5, 0.75, 1].map((t) => (
                <g key={t}>
                  <line x1={padL} y1={y(t)} x2={w - padR} y2={y(t)} stroke="#DCE2DC" strokeDasharray={t === 0 || t === 1 ? 'none' : '3 3'} />
                  <text x={padL - 8} y={y(t) + 3} textAnchor="end" fontSize="10" fill="#66736E" className="font-mono">
                    {t.toFixed(2)}
                  </text>
                </g>
              ))}
              <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke="#C5CEC5" strokeDasharray="4 4" />
              <path d={naivePath} fill="none" stroke="#9FA9A0" strokeWidth={2} strokeDasharray="5 4" />
              <path d={fusionPath} fill="none" stroke="#0E6F64" strokeWidth={2.5} />
              <text x={w / 2} y={h - 10} textAnchor="middle" fontSize="10" fill="#66736E" className="font-mono">
                False Positive Rate (Known flagged Unknown)
              </text>
            </svg>
          ) : (
            <div className="h-[220px] flex items-center justify-center text-center px-4 text-xs text-ink-muted border border-dashed border-line rounded bg-canvas">
              ROC curve computes automatically when uploaded data contains both known and unknown ground-truth labels.
            </div>
          )}
          <div className="flex flex-col gap-1.5 text-xs text-ink-secondary pt-1">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2">
                <span className="w-4 h-0.5 bg-accent inline-block" /> Reliability Fusion + Energy/k-NN
              </span>
              <span className="font-mono font-semibold text-ink">
                {meanAuroc !== null ? meanAuroc.toFixed(3) : '—'}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-2">
                <span className="w-4 h-0.5 bg-line-strong inline-block border-t border-dashed border-ink-muted" /> Naive Softmax Argmax (MSP)
              </span>
              <span className="font-mono text-ink-muted">
                {rocPoints.length > 1
                  ? (() => {
                      let auc = 0;
                      for (let i = 1; i < rocPoints.length; i++) {
                        auc +=
                          (rocPoints[i].fpr - rocPoints[i - 1].fpr) *
                          (rocPoints[i].tpr_naive + rocPoints[i - 1].tpr_naive) *
                          0.5;
                      }
                      return auc.toFixed(3);
                    })()
                  : 'plotted'}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Live Calibration & Debiasing Summary */}
      <div className="bg-surface border border-line rounded-md p-5 grid grid-cols-1 md:grid-cols-2 gap-6 text-xs text-ink-secondary leading-relaxed">
        <div>
          <h3 className="text-sm font-semibold text-ink mb-2">Calibration Telemetry</h3>
          <p>
            Temperature scalars — Audio{' '}
            <span className="font-mono text-ink">T={calibration?.temperature_audio ?? 1.38}</span>, Image{' '}
            <span className="font-mono text-ink">T={calibration?.temperature_image ?? 1.24}</span>, Habitat{' '}
            <span className="font-mono text-ink">T={calibration?.temperature_meta ?? 1.85}</span>.
            {calibration && calibration.ece_before !== null ? (
              <>
                {' '}Expected Calibration Error improved from{' '}
                <span className="font-mono text-ink">{calibration.ece_before.toFixed(3)}</span> to{' '}
                <span className="font-mono text-accent font-semibold">
                  {calibration.ece_after?.toFixed(3)}
                </span>{' '}
                across {calibration.n_known_classes} known species (K≤{calibration.subcenters_per_class} sub-centers).
              </>
            ) : (
              ' Upload labeled species data to run live NLL temperature optimization and ECE measurement.'
            )}
          </p>
          {calibration && (
            <>
              <p className="mt-2">
                Open-set thresholds ({calibration.thresholds_auto_derived ? 'auto-derived from clean known rows' : 'config defaults'}) —{' '}
                <span className="font-mono tabular-nums text-ink">
                  knownOodMax={calibration.derived_known_ood_max.toFixed(3)}
                </span>
                ,{' '}
                <span className="font-mono tabular-nums text-ink">
                  unknownOodMin={calibration.derived_unknown_ood_min.toFixed(3)}
                </span>
                ,{' '}
                <span className="font-mono tabular-nums text-ink">
                  unknownNoveltyMin={calibration.derived_unknown_novelty_min.toFixed(3)}
                </span>
                .
              </p>
              <p className="mt-2">
                Clustering &amp; prototype hyperparameters —{' '}
                <span className="font-mono tabular-nums text-ink">
                  cosineEdgeThreshold={calibration.cosine_edge_threshold.toFixed(2)}
                </span>
                ,{' '}
                <span className="font-mono tabular-nums text-ink">
                  minClusterSize={calibration.min_cluster_size}
                </span>
                ,{' '}
                <span className="font-mono tabular-nums text-ink">
                  subcentersPerClass={calibration.subcenters_per_class}
                </span>
                .
              </p>
            </>
          )}
        </div>
        <div>
          <h3 className="text-sm font-semibold text-ink mb-2">Nuisance Scrubbing &amp; Failure Safeguards</h3>
          <p>
            Confirmed low-energy rain/fog misfires are routed out prior to clustering. CORAL-lite station centering
            {calibration && calibration.debias_variance_reduction_pct > 0
              ? ` reduced inter-recorder shift variance by ${calibration.debias_variance_reduction_pct}%.`
              : ' removes microphone and camera lighting drift before cosine graph clustering.'}{' '}
            Ambiguous or conflicting samples abstain to <span className="font-mono text-ink">REVIEW_CONFLICT_OR_LOW_CONF</span> rather than forcing an argmax label.
          </p>
        </div>
      </div>
      {/* Biodiversity Trends & Ecological Correlations (PS2 §4F & §5.5) */}
      <div className="bg-surface border border-line rounded-md p-5 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3 border-b border-line pb-4">
          <div>
            <h2 className="text-sm font-semibold text-ink">Biodiversity Trends &amp; Ecological Correlations</h2>
            <p className="text-xs text-ink-muted mt-0.5">
              Live spatial, acoustic, and taxonomic distribution computed from all {rows.length} triaged records.
            </p>
          </div>
          <div className="flex flex-wrap gap-x-5 gap-y-1 text-xs font-mono tabular-nums text-ink-secondary">
            <span>
              Richness <strong className="text-ink">{ecoStats.richness}</strong> spp
            </span>
            <span>
              Shannon H&prime; <strong className="text-accent">{ecoStats.shannon.toFixed(2)}</strong>
            </span>
            <span>
              Span <strong className="text-ink">{ecoStats.uniqueDays}</strong> day(s)
            </span>
            {ecoStats.meanKnownSnr !== null && ecoStats.meanNoiseSnr !== null && (
              <span>
                SNR Δ{' '}
                <strong className="text-ink">
                  {(ecoStats.meanKnownSnr - ecoStats.meanNoiseSnr).toFixed(1)} dB
                </strong>
              </span>
            )}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Habitat x Triage Stacked Distribution */}
          <div className="lg:col-span-6 space-y-3">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-ink">Triage Distribution by Habitat</span>
              <div className="flex flex-wrap items-center gap-3 text-[11px] text-ink-muted">
                <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-accent" /> Known</span>
                <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-crimson" /> Unknown</span>
                <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-amber" /> Review</span>
                <span className="inline-flex items-center gap-1"><span className="w-2 h-2 rounded-sm bg-slate-blue" /> Noise</span>
              </div>
            </div>
            <div className="space-y-2.5">
              {ecoStats.habitats.map((h) => (
                <div key={h.name} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-ink font-medium">{h.name.replace(/_/g, ' ')}</span>
                    <span className="font-mono tabular-nums text-ink-muted text-[11px]">
                      n={h.total} · {h.richness} spp
                    </span>
                  </div>
                  <div className="h-3 w-full bg-surface-muted rounded overflow-hidden flex">
                    {h.known > 0 && (
                      <div className="bg-accent h-full" style={{ width: `${(h.known / h.total) * 100}%` }} title={`Known: ${h.known}`} />
                    )}
                    {h.unknown > 0 && (
                      <div className="bg-crimson h-full" style={{ width: `${(h.unknown / h.total) * 100}%` }} title={`Unknown: ${h.unknown}`} />
                    )}
                    {h.review > 0 && (
                      <div className="bg-amber h-full" style={{ width: `${(h.review / h.total) * 100}%` }} title={`Review: ${h.review}`} />
                    )}
                    {h.noise > 0 && (
                      <div className="bg-slate-blue h-full" style={{ width: `${(h.noise / h.total) * 100}%` }} title={`Noise: ${h.noise}`} />
                    )}
                  </div>
                </div>
              ))}
            </div>
            <div className="pt-2 border-t border-line flex flex-wrap gap-x-5 gap-y-1 text-[11px] font-mono tabular-nums text-ink-muted">
              <span>Full A+V+M: <strong className="text-ink">{ecoStats.completeAVM}</strong></span>
              <span>Audio-only: <strong className="text-ink">{ecoStats.audioOnly}</strong></span>
              <span>Vision-only: <strong className="text-ink">{ecoStats.visionOnly}</strong></span>
              <span>Missing meta: <strong className="text-ink">{ecoStats.missingMeta}</strong></span>
            </div>
          </div>

          {/* Recorder / Station Ecological Spread */}
          <div className="lg:col-span-6 overflow-x-auto thin-scroll">
            <div className="text-xs font-medium text-ink mb-2">Recorder Station Coverage &amp; Signal Quality</div>
            <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
              <thead>
                <tr className="border-b border-line bg-surface-muted/60 text-ink-secondary font-sans">
                  <th className="py-2 px-3">Station</th>
                  <th className="py-2 px-2 text-right">N</th>
                  <th className="py-2 px-2 text-right">Mean SNR</th>
                  <th className="py-2 px-2 text-right">Unknown</th>
                  <th className="py-2 px-2 text-right">Review</th>
                  <th className="py-2 px-3 text-right">Noise</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {ecoStats.stations.map((s) => (
                  <tr key={s.id} className="hover:bg-surface-muted/40">
                    <td className="py-2 px-3 text-ink font-medium">{s.id}</td>
                    <td className="py-2 px-2 text-right text-ink-secondary">{s.total}</td>
                    <td className="py-2 px-2 text-right text-ink-secondary">
                      {s.meanSnr >= 0 ? '+' : ''}{s.meanSnr.toFixed(1)} dB
                    </td>
                    <td className={`py-2 px-2 text-right ${s.unknown > 0 ? 'text-crimson font-semibold' : 'text-ink-muted'}`}>
                      {s.unknown}
                    </td>
                    <td className={`py-2 px-2 text-right ${s.review > 0 ? 'text-amber font-semibold' : 'text-ink-muted'}`}>
                      {s.review}
                    </td>
                    <td className={`py-2 px-3 text-right ${s.noise > 0 ? 'text-slate-blue font-semibold' : 'text-ink-muted'}`}>
                      {s.noise}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
};
