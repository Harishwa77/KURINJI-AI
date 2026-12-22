import React, { useState } from 'react';
import { Check, Copy } from 'lucide-react';
import { RunAuditSummary } from '../types/mission02';

interface ProtocolViewProps {
  audit: RunAuditSummary | null;
  onSelectSample: (sampleId: string) => void;
}

const CLI_COMMAND =
  'python -m src.cli.predict --manifest <your_manifest.csv> --config configs/mission02.yaml --out outputs/preds.parquet --cache outputs/cache';

export const ProtocolView: React.FC<ProtocolViewProps> = ({ audit }) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    navigator.clipboard?.writeText(CLI_COMMAND).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-line pb-5 max-w-3xl">
        <p className="text-xs font-mono text-ink-muted mb-1">
          Config-driven swap contract · Zero core code edits required
        </p>
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
          60-Second Real-Dataset Swap Protocol
        </h1>
        <p className="text-sm text-ink-secondary mt-1.5 leading-relaxed">
          When your field dataset is ready, update schema mappings and taxonomy priors inside{' '}
          <span className="font-mono text-ink">configs/mission02.yaml</span>, execute the CLI contract, and inspect the exported 22-column predictions here.
        </p>
      </div>

      {/* CLI Contract Box */}
      <div className="bg-surface border border-line rounded-md p-5 space-y-3">
        <div className="flex items-center justify-between gap-3">
          <h2 className="text-sm font-semibold text-ink">Strict CLI Inference Contract</h2>
          <button
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-surface-muted hover:bg-line text-ink rounded transition-colors whitespace-nowrap shrink-0"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-accent" /> : <Copy className="w-3.5 h-3.5" />}
            {copied ? 'Copied' : 'Copy Command'}
          </button>
        </div>
        <pre className="bg-ink text-[#E6ECE9] font-mono text-xs p-4 rounded-md overflow-x-auto leading-relaxed">
          {CLI_COMMAND}
        </pre>
      </div>

      {/* 4-Step Day-Of Checklist + Latest Audit Snapshot */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-7 bg-surface border border-line rounded-md p-5 space-y-5">
          <h2 className="text-sm font-semibold text-ink">Day-Of Adaptation Checklist</h2>
          <div className="divide-y divide-line">
            {[
              {
                num: '01',
                time: '0–15 s',
                title: 'Schema, Missingness, Duplicate & SNR Audit',
                detail:
                  'Point configs/mission02.yaml to your manifest. Verify dropped duplicates, modality drop percentages, SNR distribution, and embedding norm drift inside outputs/cache/run_audit.json.',
              },
              {
                num: '02',
                time: '15–35 s',
                title: 'Safe Calibration & Threshold Pass',
                detail:
                  'Fit per-modality temperature scalars (T ≥ 0.65) and auto-derive open-set thresholds strictly from clean labeled known rows (minimum 6 required; otherwise falls back to config defaults with a warning).',
              },
              {
                num: '03',
                time: '35–50 s',
                title: 'Top-10 Mystery Queue Sanity Check',
                detail:
                  'Inspect highest-priority anomalies to verify rain, wind gusts, and low-energy lens misfires route into ENVIRONMENTAL_NOISE instead of flooding UNKNOWN_CLUSTER.',
              },
              {
                num: '04',
                time: '50–60 s',
                title: 'Export Strict 22-Column Predictions',
                detail:
                  'Save outputs/preds.parquet (or CSV) and outputs/cache/*.json for reproducible downstream analysis, or upload the generated 22-column CSV straight back into this dashboard.',
              },
            ].map((step) => (
              <div key={step.num} className="py-4 first:pt-0 last:pb-0 flex gap-4">
                <div className="font-mono text-xs text-ink-muted shrink-0 pt-0.5 tabular-nums w-12">
                  {step.num} · {step.time}
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-ink">{step.title}</h3>
                  <p className="text-xs text-ink-secondary mt-1 leading-relaxed">{step.detail}</p>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Live Run Audit Card */}
        <div className="lg:col-span-5 bg-surface border border-line rounded-md p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-ink">Last Run Audit</h2>
            <span className="text-xs font-mono text-ink-muted">run_audit.json</span>
          </div>
          {audit ? (
            <div className="divide-y divide-line text-xs font-mono tabular-nums">
              {[
                ['Manifest Path', audit.manifest_path],
                ['Config Path', audit.config_path],
                ['Rows In / Deduplicated', `${audit.rows_in} / ${audit.deduplicated}`],
                ['Rows Out (22 cols)', String(audit.rows_out)],
                ['Missing Audio', `${audit.missing_audio_pct}%`],
                ['Missing Image', `${audit.missing_image_pct}%`],
                ['Missing Metadata', `${audit.missing_meta_pct}%`],
                ['Median SNR', `${audit.median_snr_db >= 0 ? '+' : ''}${audit.median_snr_db.toFixed(1)} dB`],
                ['Embedding Norm Drift', audit.embedding_norm_drift.toFixed(3)],
              ].map(([k, v]) => (
                <div key={k} className="py-2.5 flex items-center justify-between gap-2">
                  <span className="text-ink-muted font-sans">{k}</span>
                  <span className="text-ink font-medium truncate max-w-[200px]">{v}</span>
                </div>
              ))}
            </div>
          ) : (
            <div className="py-10 text-center text-xs text-ink-muted border border-dashed border-line rounded bg-canvas px-4">
              No run executed yet. Upload a CSV/JSON manifest or audio/image files and run the pipeline to populate live audit telemetry.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
