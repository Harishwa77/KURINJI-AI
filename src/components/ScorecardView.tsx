import React from 'react';
import { CalibrationSummary, RocPoint, ScorecardRow } from '../types/mission02';

interface ScorecardViewProps {
  scorecard: ScorecardRow[];
  rocPoints: RocPoint[];
  calibration: CalibrationSummary | null;
  sourceLabel: string;
  isRealUpload: boolean;
}

export const ScorecardView: React.FC<ScorecardViewProps> = ({
  scorecard,
  rocPoints,
  calibration,
  sourceLabel,
  isRealUpload,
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

  return (
    <div className="space-y-6">
      <div className="border-b border-line pb-5 max-w-3xl">
        <p className="text-xs font-mono text-ink-muted mb-1">
          {sourceLabel} · {isRealUpload ? 'Computed live from uploaded run' : 'Benchmark replay snapshot (102 unique records)'}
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
              {isRealUpload ? 'live upload metrics' : 'configs/mission02_benchmark.yaml'}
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
    </div>
  );
};
