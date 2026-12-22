import React, { useState } from 'react';
import { ArrowUpRight, Check, Copy } from 'lucide-react';
import { RUN_AUDIT_SNAPSHOT } from '../lib/missionData';

interface ProtocolViewProps {
  onSelectSample: (sampleId: string) => void;
}

const CLI_COMMAND =
  'python -m src.cli.predict --manifest mission02_upload_benchmark.csv --config configs/mission02.yaml --preset mission02_benchmark --out outputs/preds.parquet --cache outputs/cache';

export const ProtocolView: React.FC<ProtocolViewProps> = ({ onSelectSample }) => {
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
          When the official Ooty Hacks 2026 dataset unlocks, update schema mappings and taxonomy priors inside <span className="font-mono text-ink">configs/mission02.yaml</span>, execute the CLI contract, and freeze the demo replay cache.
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
                  'Point configs/mission02.yaml to the official manifest. Verify dropped duplicates, modality drop percentages, SNR distribution, and embedding norm drift inside outputs/cache/run_audit.json.',
              },
              {
                num: '02',
                time: '15–35 s',
                title: 'Safe Calibration & Threshold Pass',
                detail:
                  'Fit per-modality temperature scalars (audio/image/meta) and tune known_ood_max / unknown_ood_min on the validation fold without overfitting class priors.',
              },
              {
                num: '03',
                time: '35–50 s',
                title: 'Top-10 Mystery Queue Sanity Check',
                detail:
                  'Inspect highest-priority anomalies to verify monsoon rain, wind gusts, and wet-strap lens misfires route into ENVIRONMENTAL_NOISE instead of flooding UNKNOWN_CLUSTER.',
              },
              {
                num: '04',
                time: '50–60 s',
                title: 'Final CLI Run & Frozen Replay Cache',
                detail:
                  'Commit outputs/preds.parquet and outputs/cache/*.json for zero-downtime offline replay during judging. Launch the dashboard against the frozen snapshot.',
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

        {/* Last Run Audit Card */}
        <div className="lg:col-span-5 bg-surface border border-line rounded-md p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-ink">Last Run Audit Snapshot</h2>
            <span className="text-xs font-mono text-ink-muted">run_audit.json</span>
          </div>
          <div className="divide-y divide-line text-xs font-mono tabular-nums">
            {[
              ['Manifest Path', RUN_AUDIT_SNAPSHOT.manifest_path],
              ['Config Path', RUN_AUDIT_SNAPSHOT.config_path],
              ['Rows In / Deduplicated', `${RUN_AUDIT_SNAPSHOT.rows_in} / ${RUN_AUDIT_SNAPSHOT.deduplicated}`],
              ['Rows Out (22 cols)', String(RUN_AUDIT_SNAPSHOT.rows_out)],
              ['Missing Audio', `${RUN_AUDIT_SNAPSHOT.missing_audio_pct}%`],
              ['Missing Image', `${RUN_AUDIT_SNAPSHOT.missing_image_pct}%`],
              ['Missing Metadata', `${RUN_AUDIT_SNAPSHOT.missing_meta_pct}%`],
              ['Median SNR', `+${RUN_AUDIT_SNAPSHOT.median_snr_db.toFixed(1)} dB`],
              ['Embedding Norm Drift', RUN_AUDIT_SNAPSHOT.embedding_norm_drift.toFixed(3)],
            ].map(([k, v]) => (
              <div key={k} className="py-2.5 flex items-center justify-between gap-2">
                <span className="text-ink-muted font-sans">{k}</span>
                <span className="text-ink font-medium truncate max-w-[200px]">{v}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* 3-Minute Narrative Script */}
      <div className="bg-surface border border-line rounded-md p-5 space-y-4">
        <div>
          <h2 className="text-sm font-semibold text-ink">3-Minute Judge Narrative Script</h2>
          <p className="text-xs text-ink-muted mt-0.5">
            Click any act to jump straight into the corresponding live evidence panel.
          </p>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {[
            {
              act: 'Act 1 · 0:00–0:55',
              title: 'Verified Known Win',
              sample: 'UPL_0040',
              body: 'Open val_clean Nilgiritragus hylocrius capture: 79.4% calibrated confidence, OOD 0.100, habitat prior 0.883, weights audio 0.467 / image 0.362 / meta 0.171 (10/10 val_clean, 40/40 train_clean, 8/8 missing_modality).',
            },
            {
              act: 'Act 2 · 0:55–1:55',
              title: 'Conflict & Noise Catch',
              sample: 'UPL_0063',
              body: 'Inspect UPL_0063 AUDIO_VS_IMAGE (Montecincla 87% vs Sholicola 91%), UPL_0064 BIOLOGY_VS_HABITAT (prior 0.069, tea_edge_buffer), UPL_0095 rain capture (bio-energy 0.21, SNR -4.7 dB, blur 0.19, novelty 0.042 → ENVIRONMENTAL_NOISE), and UPL_0052 (SNR -2.2 dB, novelty 0.055 → review). 8/8 conflicts, 8/8 noise, 12/12 noisy knowns.',
            },
            {
              act: 'Act 3 · 1:55–3:00',
              title: 'Novel Cluster Discovery',
              sample: 'UPL_0083',
              body: 'Open CLU_01 (medoid UPL_0083, size 8, stability 1.000, CANDIDATE_NOVEL_SPECIES) and CLU_02 (medoid UPL_0090, size 8, stability 1.000, CANDIDATE_NOVEL_SPECIES, audio-only drops grouped). 16/16 heldout_unknown abstained, AUROC 0.988, FPR@95TPR 2.6%.',
            },
          ].map((item) => (
            <button
              key={item.sample}
              onClick={() => onSelectSample(item.sample)}
              className="text-left p-4 rounded-md border border-line bg-canvas hover:bg-surface-muted transition-colors flex flex-col justify-between gap-3"
            >
              <div>
                <div className="text-[11px] font-mono text-ink-muted">{item.act}</div>
                <div className="text-sm font-semibold text-ink mt-1">{item.title}</div>
                <p className="text-xs text-ink-secondary mt-1.5 leading-relaxed">{item.body}</p>
              </div>
              <div className="inline-flex items-center gap-1 text-xs font-medium text-accent">
                Open {item.sample}
                <ArrowUpRight className="w-3.5 h-3.5" />
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
