import React, { useRef, useState } from 'react';
import {
  ArrowRight,
  CheckCircle2,
  Download,
  FileAudio,
  FileImage,
  FileSpreadsheet,
  Play,
  RotateCcw,
  Trash2,
} from 'lucide-react';
import {
  autoDetectColumnMapping,
  downloadEmptyTemplateCsv,
  downloadSampleBenchmarkCsv,
  ParsedTable,
  parseCsvText,
  parseJsonManifest,
} from '../lib/csvParser';
import {
  DEFAULT_PIPELINE_CONFIG,
  isPrecomputedPredsTable,
  runMission02Pipeline,
  UploadDefaults,
} from '../lib/mlEngine';
import {
  ColumnMapping,
  PipelineConfig,
  PipelineRunResult,
} from '../types/mission02';
import { ProtocolView } from './ProtocolView';

interface UploadRunViewProps {
  isRealUpload: boolean;
  lastResult: PipelineRunResult | null;
  onRunComplete: (result: PipelineRunResult) => void;
  onResetToDemo: () => void;
  onNavigateTab: (tab: 'queue' | 'clusters' | 'scorecard') => void;
  onSelectSample: (sampleId: string) => void;
}

const MAPPING_FIELDS: { key: keyof ColumnMapping; label: string }[] = [
  { key: 'sample_id', label: 'Sample ID' },
  { key: 'species_label', label: 'Species / Label' },
  { key: 'split', label: 'Split / Regime' },
  { key: 'audio_path', label: 'Audio File' },
  { key: 'image_path', label: 'Image File' },
  { key: 'recorder_id', label: 'Recorder / Station' },
  { key: 'habitat', label: 'Habitat' },
  { key: 'season', label: 'Season' },
  { key: 'snr_db', label: 'SNR (dB)' },
  { key: 'blur_score', label: 'Blur / Sharpness' },
  { key: 'bio_energy', label: 'Bio Energy' },
  { key: 'audio_emb', label: 'Audio Embedding' },
  { key: 'vision_emb', label: 'Vision Embedding' },
  { key: 'lat', label: 'Latitude' },
  { key: 'lon', label: 'Longitude' },
];

export const UploadRunView: React.FC<UploadRunViewProps> = ({
  isRealUpload,
  lastResult,
  onRunComplete,
  onResetToDemo,
  onNavigateTab,
  onSelectSample,
}) => {
  const [subTab, setSubTab] = useState<'pipeline' | 'protocol'>('pipeline');
  const [manifest, setManifest] = useState<ParsedTable | null>(null);
  const [mapping, setMapping] = useState<ColumnMapping | null>(null);
  const [audioFiles, setAudioFiles] = useState<File[]>([]);
  const [imageFiles, setImageFiles] = useState<File[]>([]);
  const [config, setConfig] = useState<PipelineConfig>(DEFAULT_PIPELINE_CONFIG);
  const [defaults, setDefaults] = useState<UploadDefaults>({
    recorderId: 'STATION_01',
    habitat: 'shola_forest',
    season: 'post_monsoon',
    elevationM: 2140,
    lat: 11.4102,
    lon: 76.695,
  });

  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const manifestInputRef = useRef<HTMLInputElement>(null);
  const audioInputRef = useRef<HTMLInputElement>(null);
  const imageInputRef = useRef<HTMLInputElement>(null);

  const handleManifestFile = async (file: File) => {
    setError(null);
    try {
      const text = await file.text();
      const parsed = file.name.toLowerCase().endsWith('.json')
        ? parseJsonManifest(text, file.name)
        : parseCsvText(text, file.name);
      if (parsed.rows.length === 0) {
        setError('Uploaded file contains no data rows.');
        return;
      }
      setManifest(parsed);
      setMapping(autoDetectColumnMapping(parsed.headers));
    } catch (e) {
      setError(`Could not parse ${file.name}: ${e instanceof Error ? e.message : 'invalid format'}`);
    }
  };

  const handleAudioSelect = (list: FileList | null) => {
    if (!list) return;
    setError(null);
    setAudioFiles((prev) => [...prev, ...Array.from(list)]);
  };

  const handleImageSelect = (list: FileList | null) => {
    if (!list) return;
    setError(null);
    setImageFiles((prev) => [...prev, ...Array.from(list)]);
  };

  const handleRun = async () => {
    if (!manifest && audioFiles.length === 0 && imageFiles.length === 0) {
      setError('Upload a CSV/JSON manifest or at least one audio/image file first.');
      return;
    }
    setRunning(true);
    setError(null);
    setLogs(['Initializing Mission 02 multimodal ML pipeline...']);
    try {
      const res = await runMission02Pipeline({
        manifest,
        mapping,
        audioFiles,
        imageFiles,
        defaults,
        config,
        onLog: (m) => setLogs((prev) => [...prev, m]),
      });
      onRunComplete(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Pipeline execution failed.');
    } finally {
      setRunning(false);
    }
  };

  const isPredsFile = manifest ? isPrecomputedPredsTable(manifest.headers) : false;

  return (
    <div className="space-y-6">
      {/* Header & Sub-tab Switch */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-line pb-5">
        <div className="max-w-2xl">
          <p className="text-xs font-mono text-ink-muted mb-1">
            Client-side DSP, Vision, Calibration &amp; Open-Set ML Pipeline · Runs privately in browser
          </p>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
            Upload Data &amp; Run ML Pipeline
          </h1>
          <p className="text-sm text-ink-secondary mt-1.5 leading-relaxed">
            Drop real audio recordings, camera-trap photos, or a CSV/JSON manifest. The engine extracts PCEN &amp; Laplacian features, fits multi-prototype sub-centers, calibrates per-modality temperatures, debiases station drift, and runs bootstrap-stable open-set clustering.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <div className="inline-flex items-center p-1 bg-surface-muted border border-line rounded-md">
            <button
              onClick={() => setSubTab('pipeline')}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                subTab === 'pipeline' ? 'bg-surface text-ink border border-line' : 'text-ink-secondary hover:text-ink'
              }`}
            >
              Upload &amp; Run
            </button>
            <button
              onClick={() => setSubTab('protocol')}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                subTab === 'protocol' ? 'bg-surface text-ink border border-line' : 'text-ink-secondary hover:text-ink'
              }`}
            >
              CLI &amp; 60s Protocol
            </button>
          </div>
          {isRealUpload && (
            <button
              onClick={onResetToDemo}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium border border-line rounded-md bg-surface hover:bg-surface-muted text-ink-secondary hover:text-ink whitespace-nowrap shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Restore Demo
            </button>
          )}
        </div>
      </div>

      {subTab === 'protocol' ? (
        <ProtocolView onSelectSample={onSelectSample} />
      ) : (
        <div className="space-y-6">
          {/* Template Download Strip */}
          <div className="bg-surface border border-line rounded-md px-4 py-3 flex flex-col md:flex-row md:items-center justify-between gap-3">
            <div className="text-xs text-ink-secondary">
              <span className="font-semibold text-ink">Need a test file?</span> Download a ready-to-run 94-row stress benchmark CSV with embeddings (or a blank manifest template) and upload it right below.
            </div>
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <button
                onClick={downloadSampleBenchmarkCsv}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-surface-muted hover:bg-line text-ink rounded transition-colors whitespace-nowrap shrink-0"
              >
                <Download className="w-3.5 h-3.5" />
                Download Benchmark CSV
              </button>
              <button
                onClick={downloadEmptyTemplateCsv}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border border-line hover:bg-surface-muted text-ink-secondary hover:text-ink rounded transition-colors whitespace-nowrap shrink-0"
              >
                <Download className="w-3.5 h-3.5" />
                Manifest Template
              </button>
            </div>
          </div>

          {/* 3-Column Multimodal Dropzone Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {/* CSV / JSON Manifest Dropzone */}
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                const f = e.dataTransfer.files?.[0];
                if (f) handleManifestFile(f);
              }}
              className="bg-surface border border-dashed border-line-strong rounded-md p-5 flex flex-col justify-between gap-4"
            >
              <div>
                <div className="flex items-center gap-2 text-ink">
                  <FileSpreadsheet className="w-4 h-4 text-accent" />
                  <h2 className="text-sm font-semibold">Manifest / Data Table</h2>
                </div>
                <p className="text-xs text-ink-muted mt-1.5 leading-relaxed">
                  CSV or JSON (BirdCLEF, Xeno-canto, iWildCam, GBIF, feature embeddings, or 22-column <span className="font-mono">preds.csv</span>).
                </p>
              </div>

              {manifest ? (
                <div className="bg-surface-muted border border-line rounded p-3 flex items-center justify-between gap-2 text-xs">
                  <div className="min-w-0">
                    <div className="font-mono font-semibold text-ink truncate">{manifest.fileName}</div>
                    <div className="text-ink-muted mt-0.5 tabular-nums">
                      {manifest.rows.length} rows · {manifest.headers.length} columns
                      {isPredsFile ? ' · 22-col preds' : ''}
                    </div>
                  </div>
                  <button
                    onClick={() => {
                      setManifest(null);
                      setMapping(null);
                    }}
                    className="p-1.5 text-ink-muted hover:text-crimson"
                    aria-label="Remove manifest"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              ) : (
                <button
                  onClick={() => manifestInputRef.current?.click()}
                  className="w-full py-2 px-3 text-xs font-medium border border-line rounded bg-surface-muted hover:bg-line text-ink transition-colors"
                >
                  Choose CSV / JSON File
                </button>
              )}
              <input
                ref={manifestInputRef}
                type="file"
                accept=".csv,.json,text/csv,application/json"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleManifestFile(f);
                  e.target.value = '';
                }}
              />
            </div>

            {/* Real Audio Dropzone */}
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                handleAudioSelect(e.dataTransfer.files);
              }}
              className="bg-surface border border-dashed border-line-strong rounded-md p-5 flex flex-col justify-between gap-4"
            >
              <div>
                <div className="flex items-center gap-2 text-ink">
                  <FileAudio className="w-4 h-4 text-accent" />
                  <h2 className="text-sm font-semibold">Audio Recordings</h2>
                </div>
                <p className="text-xs text-ink-muted mt-1.5 leading-relaxed">
                  Real <span className="font-mono">.wav, .mp3, .ogg, .flac, .m4a</span> files. Extracts true FFT, Mel filterbank, PCEN denoising, SNR (dB), and peak window.
                </p>
              </div>

              <div className="space-y-2">
                {audioFiles.length > 0 && (
                  <div className="flex items-center justify-between bg-surface-muted border border-line rounded px-3 py-2 text-xs">
                    <span className="font-mono text-ink tabular-nums">
                      {audioFiles.length} audio file{audioFiles.length === 1 ? '' : 's'} queued
                    </span>
                    <button
                      onClick={() => setAudioFiles([])}
                      className="text-ink-muted hover:text-crimson text-[11px]"
                    >
                      Clear
                    </button>
                  </div>
                )}
                <button
                  onClick={() => audioInputRef.current?.click()}
                  className="w-full py-2 px-3 text-xs font-medium border border-line rounded bg-surface-muted hover:bg-line text-ink transition-colors"
                >
                  Add Audio Files
                </button>
              </div>
              <input
                ref={audioInputRef}
                type="file"
                multiple
                accept="audio/*,.wav,.mp3,.ogg,.flac,.m4a"
                className="hidden"
                onChange={(e) => {
                  handleAudioSelect(e.target.files);
                  e.target.value = '';
                }}
              />
            </div>

            {/* Real Image Dropzone */}
            <div
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                handleImageSelect(e.dataTransfer.files);
              }}
              className="bg-surface border border-dashed border-line-strong rounded-md p-5 flex flex-col justify-between gap-4"
            >
              <div>
                <div className="flex items-center gap-2 text-ink">
                  <FileImage className="w-4 h-4 text-accent" />
                  <h2 className="text-sm font-semibold">Camera-Trap Images</h2>
                </div>
                <p className="text-xs text-ink-muted mt-1.5 leading-relaxed">
                  Real <span className="font-mono">.jpg, .png, .webp</span> captures. Computes Laplacian sharpness, 4×4 patch occlusion boxes, and visual embeddings.
                </p>
              </div>

              <div className="space-y-2">
                {imageFiles.length > 0 && (
                  <div className="flex items-center justify-between bg-surface-muted border border-line rounded px-3 py-2 text-xs">
                    <span className="font-mono text-ink tabular-nums">
                      {imageFiles.length} image{imageFiles.length === 1 ? '' : 's'} queued
                    </span>
                    <button
                      onClick={() => setImageFiles([])}
                      className="text-ink-muted hover:text-crimson text-[11px]"
                    >
                      Clear
                    </button>
                  </div>
                )}
                <button
                  onClick={() => imageInputRef.current?.click()}
                  className="w-full py-2 px-3 text-xs font-medium border border-line rounded bg-surface-muted hover:bg-line text-ink transition-colors"
                >
                  Add Image Files
                </button>
              </div>
              <input
                ref={imageInputRef}
                type="file"
                multiple
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  handleImageSelect(e.target.files);
                  e.target.value = '';
                }}
              />
            </div>
          </div>

          {/* Interactive Column Mapper (when raw CSV/JSON uploaded) */}
          {manifest && mapping && !isPredsFile && (
            <div className="bg-surface border border-line rounded-md p-5 space-y-4">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-sm font-semibold text-ink">Auto-Detected Column Mapping</h2>
                  <p className="text-xs text-ink-muted mt-0.5">
                    Adjust any field below to match your dataset schema with zero code changes.
                  </p>
                </div>
                <span className="text-xs font-mono text-ink-muted">
                  {manifest.rows.length} rows ready
                </span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
                {MAPPING_FIELDS.map((field) => (
                  <label key={field.key} className="block space-y-1">
                    <span className="text-[11px] text-ink-secondary">{field.label}</span>
                    <select
                      value={mapping[field.key]}
                      onChange={(e) =>
                        setMapping((prev) =>
                          prev ? { ...prev, [field.key]: e.target.value } : prev
                        )
                      }
                      className="w-full px-2 py-1.5 text-xs font-mono bg-canvas border border-line rounded text-ink focus:outline-none focus:border-accent"
                    >
                      <option value="">— none —</option>
                      {manifest.headers.map((h) => (
                        <option key={h} value={h}>
                          {h}
                        </option>
                      ))}
                    </select>
                  </label>
                ))}
              </div>
            </div>
          )}

          {/* Default Context + Hyperparameters Panel */}
          <div className="bg-surface border border-line rounded-md p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-ink">ML Calibration &amp; Open-Set Configuration</h2>
                <p className="text-xs text-ink-muted mt-0.5">
                  Mirrors <span className="font-mono text-ink">configs/mission02.yaml</span> — tune thresholds for sub-centers, CORAL debiasing, and 4-way abstention.
                </p>
              </div>
              <button
                onClick={() => setShowAdvanced((v) => !v)}
                className="px-3 py-1.5 text-xs font-medium border border-line rounded bg-surface-muted hover:bg-line text-ink"
              >
                {showAdvanced ? 'Hide Parameters' : 'Tune Parameters'}
              </button>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs">
              <label className="flex items-center gap-2 select-none cursor-pointer col-span-2 sm:col-span-1">
                <input
                  type="checkbox"
                  checked={config.autoCalibrate}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, autoCalibrate: e.target.checked }))
                  }
                  className="accent-accent"
                />
                <span className="font-medium text-ink">Auto NLL Temperature Scaling</span>
              </label>

              <label className="block space-y-1">
                <div className="flex justify-between">
                  <span className="text-ink-secondary">Sub-Centers / Class</span>
                  <span className="font-mono tabular-nums text-ink">{config.subcentersPerClass}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={5}
                  step={1}
                  value={config.subcentersPerClass}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, subcentersPerClass: Number(e.target.value) }))
                  }
                  className="w-full accent-accent"
                />
              </label>

              <label className="block space-y-1">
                <div className="flex justify-between">
                  <span className="text-ink-secondary">CORAL Debiasing</span>
                  <span className="font-mono tabular-nums text-ink">{config.debiasStrength.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={config.debiasStrength}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, debiasStrength: Number(e.target.value) }))
                  }
                  className="w-full accent-accent"
                />
              </label>

              <label className="block space-y-1">
                <div className="flex justify-between">
                  <span className="text-ink-secondary">Unknown OOD Min</span>
                  <span className="font-mono tabular-nums text-ink">{config.unknownOodMin.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.3}
                  max={0.85}
                  step={0.02}
                  value={config.unknownOodMin}
                  onChange={(e) =>
                    setConfig((c) => ({ ...c, unknownOodMin: Number(e.target.value) }))
                  }
                  className="w-full accent-accent"
                />
              </label>
            </div>

            {showAdvanced && (
              <div className="pt-4 border-t border-line grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs">
                <label className="block space-y-1">
                  <span className="text-ink-secondary">Known Conf Min ({config.knownConfMin.toFixed(2)})</span>
                  <input
                    type="range"
                    min={0.4}
                    max={0.9}
                    step={0.02}
                    value={config.knownConfMin}
                    onChange={(e) => setConfig((c) => ({ ...c, knownConfMin: Number(e.target.value) }))}
                    className="w-full accent-accent"
                  />
                </label>
                <label className="block space-y-1">
                  <span className="text-ink-secondary">Cosine Cluster θ ({config.cosineEdgeThreshold.toFixed(2)})</span>
                  <input
                    type="range"
                    min={0.3}
                    max={0.85}
                    step={0.02}
                    value={config.cosineEdgeThreshold}
                    onChange={(e) => setConfig((c) => ({ ...c, cosineEdgeThreshold: Number(e.target.value) }))}
                    className="w-full accent-accent"
                  />
                </label>
                <label className="block space-y-1">
                  <span className="text-ink-secondary">Bootstrap Runs ({config.bootstrapRuns})</span>
                  <input
                    type="range"
                    min={5}
                    max={40}
                    step={5}
                    value={config.bootstrapRuns}
                    onChange={(e) => setConfig((c) => ({ ...c, bootstrapRuns: Number(e.target.value) }))}
                    className="w-full accent-accent"
                  />
                </label>
                <label className="block space-y-1">
                  <span className="text-ink-secondary">Min Cluster Size ({config.minClusterSize})</span>
                  <input
                    type="range"
                    min={2}
                    max={8}
                    step={1}
                    value={config.minClusterSize}
                    onChange={(e) => setConfig((c) => ({ ...c, minClusterSize: Number(e.target.value) }))}
                    className="w-full accent-accent"
                  />
                </label>
                <label className="block space-y-1">
                  <span className="text-ink-secondary">Default Station ID</span>
                  <input
                    type="text"
                    value={defaults.recorderId}
                    onChange={(e) => setDefaults((d) => ({ ...d, recorderId: e.target.value }))}
                    className="w-full px-2 py-1 font-mono bg-canvas border border-line rounded text-ink"
                  />
                </label>
                <label className="block space-y-1">
                  <span className="text-ink-secondary">Default Habitat</span>
                  <select
                    value={defaults.habitat}
                    onChange={(e) => setDefaults((d) => ({ ...d, habitat: e.target.value }))}
                    className="w-full px-2 py-1 font-mono bg-canvas border border-line rounded text-ink"
                  >
                    <option value="shola_forest">shola_forest</option>
                    <option value="riparian_stream">riparian_stream</option>
                    <option value="montane_grassland">montane_grassland</option>
                    <option value="bamboo_thicket">bamboo_thicket</option>
                    <option value="tea_edge_buffer">tea_edge_buffer</option>
                  </select>
                </label>
                <label className="block space-y-1 col-span-2">
                  <span className="text-ink-secondary">Unknown Label Keywords (comma-separated)</span>
                  <input
                    type="text"
                    value={config.unknownLabelKeywords}
                    onChange={(e) => setConfig((c) => ({ ...c, unknownLabelKeywords: e.target.value }))}
                    className="w-full px-2 py-1 font-mono bg-canvas border border-line rounded text-ink"
                  />
                </label>
              </div>
            )}

            <div className="pt-3 border-t border-line flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="text-xs text-ink-muted">
                Audio and images are matched to manifest rows automatically by filename stem.
              </div>
              <button
                onClick={handleRun}
                disabled={running}
                className="inline-flex items-center justify-center gap-2 px-5 py-2.5 text-xs font-semibold text-white bg-accent hover:bg-accent-hover disabled:opacity-50 rounded-md transition-colors whitespace-nowrap shrink-0"
              >
                <Play className="w-3.5 h-3.5" />
                {running ? 'Running ML Pipeline...' : 'Run Full ML Pipeline'}
              </button>
            </div>
          </div>

          {error && (
            <div className="bg-crimson-soft border border-crimson/30 rounded-md px-4 py-3 text-xs text-crimson font-medium">
              {error}
            </div>
          )}

          {/* Execution Trace & Real Calibration Output */}
          {(logs.length > 0 || lastResult) && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <div className="lg:col-span-7 bg-ink text-[#E6ECE9] rounded-md p-4 font-mono text-xs space-y-1.5 max-h-64 overflow-y-auto thin-scroll">
                <div className="text-[#9FB0A9] pb-1 border-b border-white/10">
                  Pipeline Execution Trace
                </div>
                {(logs.length > 0 ? logs : lastResult?.runLogs ?? []).map((line, i) => (
                  <div key={i} className="leading-relaxed">
                    {line}
                  </div>
                ))}
              </div>

              {lastResult && (
                <div className="lg:col-span-5 bg-surface border border-line rounded-md p-5 space-y-4">
                  <div className="flex items-center gap-2 text-accent text-sm font-semibold">
                    <CheckCircle2 className="w-4 h-4" />
                    <span>{lastResult.sourceLabel}</span>
                  </div>
                  <div className="grid grid-cols-2 gap-3 text-xs font-mono tabular-nums">
                    <div>
                      <span className="text-ink-muted block text-[11px] font-sans">Rows Out / Deduped</span>
                      <span className="text-ink font-semibold">
                        {lastResult.audit.rows_out} / {lastResult.audit.deduplicated}
                      </span>
                    </div>
                    <div>
                      <span className="text-ink-muted block text-[11px] font-sans">CORAL Variance Cut</span>
                      <span className="text-ink font-semibold">
                        -{lastResult.calibration.debias_variance_reduction_pct}%
                      </span>
                    </div>
                    <div>
                      <span className="text-ink-muted block text-[11px] font-sans">Temp (Aud / Img)</span>
                      <span className="text-ink font-semibold">
                        {lastResult.calibration.temperature_audio} / {lastResult.calibration.temperature_image}
                      </span>
                    </div>
                    <div>
                      <span className="text-ink-muted block text-[11px] font-sans">ECE Before → After</span>
                      <span className="text-ink font-semibold">
                        {lastResult.calibration.ece_before !== null
                          ? `${lastResult.calibration.ece_before.toFixed(3)} → ${lastResult.calibration.ece_after?.toFixed(3)}`
                          : 'Unsupervised'}
                      </span>
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-2 pt-2 border-t border-line">
                    <button
                      onClick={() => onNavigateTab('queue')}
                      className="inline-flex items-center gap-1 px-3 py-1.5 text-xs font-medium bg-accent text-white hover:bg-accent-hover rounded"
                    >
                      Open Queue <ArrowRight className="w-3 h-3" />
                    </button>
                    <button
                      onClick={() => onNavigateTab('clusters')}
                      className="px-3 py-1.5 text-xs font-medium bg-surface-muted hover:bg-line text-ink rounded"
                    >
                      Clusters ({lastResult.clusters.length})
                    </button>
                    <button
                      onClick={() => onNavigateTab('scorecard')}
                      className="px-3 py-1.5 text-xs font-medium border border-line hover:bg-surface-muted text-ink rounded"
                    >
                      Scorecard
                    </button>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
