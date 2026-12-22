export type TriageStatus =
  | 'KNOWN_SPECIES'
  | 'ENVIRONMENTAL_NOISE'
  | 'UNKNOWN_CLUSTER'
  | 'REVIEW_CONFLICT_OR_LOW_CONF';

export type ConflictType =
  | 'NONE'
  | 'AUDIO_VS_IMAGE'
  | 'BIOLOGY_VS_HABITAT'
  | 'LOW_SIGNAL_AMBIGUITY';

export type ClusterNoveltyType =
  | 'NONE'
  | 'CANDIDATE_NOVEL_SPECIES'
  | 'KNOWN_VARIANT_OR_DIALECT'
  | 'RECURRING_BIO_MOTIF'
  | 'SINGLETON_ANOMALY';

export type ReplayMode = 'snapshot' | 'stress_minus5db' | 'real_drop_audit';

export type NavTab = 'upload' | 'queue' | 'inspector' | 'clusters' | 'scorecard';

export interface TopKEntry {
  species: string;
  prob: number;
}

export interface OcclusionBox {
  x: number;
  y: number;
  w: number;
  h: number;
  label: string;
}

export interface AudioProfile {
  call_type: 'whistle' | 'chortle' | 'frog_trill' | 'owlet_hoot' | 'cicada_buzz' | 'rain_noise';
  base_freq_hz: number;
  peak_freq_hz: number;
  secondary_freq_hz?: number;
  duration_sec: number;
}

export interface SampleEvidence {
  weights: { audio: number; image: number; meta: number };
  audio_conf: number | null;
  image_conf: number | null;
  meta_conf: number | null;
  audio_top_species: string | null;
  image_top_species: string | null;
  peak_window_sec: [number, number];
  occlusion_boxes: OcclusionBox[];
  recorder_id: string;
  captured_at: string;
  habitat: string | null;
  season: string | null;
  elevation_m: number | null;
  lat: number | null;
  lon: number | null;
  image_url: string | null;
  /** Live object URL when user uploads a real audio file */
  audio_url?: string | null;
  /** Extracted real spectrogram matrices [freq_bins][time_frames], values 0..1 */
  spectrogram_pcen?: number[][];
  spectrogram_raw?: number[][];
  spectrogram_max_hz?: number;
  spectral_flatness?: number;
  bio_energy?: number;
  audio_profile: AudioProfile;
  overlap_present: boolean;
  demo_story?: 'known_win' | 'conflict_catch' | 'novel_cluster' | 'noise_scrub';
  // Projection coordinates (biased raw vs CORAL-debiased)
  proj_raw: [number, number];
  proj_debiased: [number, number];
  cluster_role?: 'medoid' | 'boundary' | 'member';
  common_name: string;
}

/** Exact 22 mandatory columns matching configs/mission02.yaml and src/cli/predict.py */
export interface PredictionRow {
  sample_id: string;
  split: string;
  audio_present: boolean;
  image_present: boolean;
  meta_present: boolean;
  triage_status: TriageStatus;
  predicted_species: string;
  top_k_json: string;
  cal_confidence: number;
  ood_score: number;
  novelty_score: number;
  snr_db: number;
  blur_score: number;
  eco_plausibility: number;
  conflict_flag: boolean;
  conflict_type: ConflictType;
  cluster_id: string;
  cluster_novelty_type: ClusterNoveltyType;
  cluster_stability: number;
  priority_score: number;
  explanation_1line: string;
  evidence_json: string;
  // Pre-parsed helpers for fast UI rendering
  top_k: TopKEntry[];
  evidence: SampleEvidence;
}

export interface ClusterSummary {
  cluster_id: string;
  size: number;
  stability: number;
  novelty_type: ClusterNoveltyType;
  max_known_similarity: number;
  cross_modal_rate: number;
  recurrence_days: number;
  medoid_sample_id: string;
  boundary_sample_id: string;
  dominant_habitat: string;
  acoustic_signature: string;
  summary: string;
  image_url: string | null;
  centroid?: [number, number];
}

export interface ScorecardRow {
  regime: string;
  split_key: string;
  n_samples: number;
  auroc: number | null;
  fpr95: number | null;
  abstention_accuracy: number;
  known_accuracy: number | null;
  cluster_stability: number | null;
  delta_vs_baseline_auroc: number | null;
}

export interface RocPoint {
  fpr: number;
  tpr_fusion: number;
  tpr_naive: number;
}

export interface CalibrationSummary {
  auto_calibrated: boolean;
  temperature_audio: number;
  temperature_image: number;
  temperature_meta: number;
  ece_before: number | null;
  ece_after: number | null;
  n_known_classes: number;
  subcenters_per_class: number;
  has_ground_truth: boolean;
  debias_variance_reduction_pct: number;
  thresholds_auto_derived: boolean;
  derived_known_ood_max: number;
  derived_unknown_ood_min: number;
  derived_unknown_novelty_min: number;
  cosine_edge_threshold: number;
  min_cluster_size: number;
}

export interface RunAuditSummary {
  rows_in: number;
  deduplicated: number;
  rows_out: number;
  missing_audio_pct: number;
  missing_image_pct: number;
  missing_meta_pct: number;
  median_snr_db: number;
  embedding_norm_drift: number;
  config_path: string;
  manifest_path: string;
  last_run_iso: string;
}

export interface PipelineConfig {
  autoCalibrate: boolean;
  subcentersPerClass: number;
  debiasStrength: number;
  cosineEdgeThreshold: number;
  minClusterSize: number;
  bootstrapRuns: number;
  knownConfMin: number;
  knownOodMax: number;
  unknownOodMin: number;
  unknownNoveltyMin: number;
  noiseSnrMaxDb: number;
  noiseBlurMax: number;
  noiseBioEnergyMax: number;
  ecoPlausibilityMin: number;
  conflictProbGapMin: number;
  baseWeightAudio: number;
  baseWeightImage: number;
  baseWeightMeta: number;
  unknownLabelKeywords: string;
}

export interface ColumnMapping {
  sample_id: string;
  split: string;
  species_label: string;
  audio_path: string;
  image_path: string;
  recorder_id: string;
  captured_at: string;
  habitat: string;
  season: string;
  elevation_m: string;
  lat: string;
  lon: string;
  snr_db: string;
  blur_score: string;
  bio_energy: string;
  audio_emb: string;
  vision_emb: string;
}

export interface PipelineRunResult {
  rows: PredictionRow[];
  clusters: ClusterSummary[];
  scorecard: ScorecardRow[];
  rocPoints: RocPoint[];
  audit: RunAuditSummary;
  calibration: CalibrationSummary;
  habitatPriors: Record<string, Record<string, number>>;
  sourceLabel: string;
  isRealUpload: boolean;
  runLogs: string[];
}
