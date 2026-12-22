import benchmarkSnapshot from '../data/benchmarkSnapshot.json';
import {
  CalibrationSummary,
  ClusterSummary,
  PredictionRow,
  RocPoint,
  RunAuditSummary,
  ScorecardRow,
} from '../types/mission02';

export const IMG_LAUGHINGTHRUSH = '/src/assets/images/ct_nilgiri_laughingthrush_1797686099963.jpg';
export const IMG_WHISTLING_THRUSH = '/src/assets/images/ct_malabar_whistling_thrush_1797686101962.jpg';
export const IMG_CIVET_OCCLUDED = '/src/assets/images/ct_occluded_canopy_mammal_1797686103369.jpg';
export const IMG_RAIN_ARTIFACT = '/src/assets/images/ct_rain_strap_artifact_1797686099902.jpg';
export const IMG_NOVEL_FROG = '/src/assets/images/ct_novel_shola_frog_1797686103424.jpg';

export const MANDATORY_COLUMNS = [
  'sample_id',
  'split',
  'audio_present',
  'image_present',
  'meta_present',
  'triage_status',
  'predicted_species',
  'top_k_json',
  'cal_confidence',
  'ood_score',
  'novelty_score',
  'snr_db',
  'blur_score',
  'eco_plausibility',
  'conflict_flag',
  'conflict_type',
  'cluster_id',
  'cluster_novelty_type',
  'cluster_stability',
  'priority_score',
  'explanation_1line',
  'evidence_json',
] as const;

interface BenchmarkSnapshotPayload {
  rows: PredictionRow[];
  clusters: ClusterSummary[];
  scorecard: ScorecardRow[];
  rocPoints: RocPoint[];
  audit: RunAuditSummary;
  calibration: CalibrationSummary;
  habitatPriors: Record<string, Record<string, number>>;
  sourceLabel: string;
  runLogs: string[];
}

const SNAPSHOT = benchmarkSnapshot as unknown as BenchmarkSnapshotPayload;

const DEMO_STORY_MAP: Record<string, 'known_win' | 'conflict_catch' | 'novel_cluster' | 'noise_scrub'> = {
  UPL_0040: 'known_win',
  UPL_0063: 'conflict_catch',
  UPL_0095: 'noise_scrub',
  UPL_0083: 'novel_cluster',
};

export const HABITAT_PRIOR_TABLE: Record<string, Record<string, number>> = SNAPSHOT.habitatPriors;

export const CLUSTER_SUMMARIES: ClusterSummary[] = SNAPSHOT.clusters;

export const STRESS_SCORECARD: ScorecardRow[] = SNAPSHOT.scorecard;

export const RUN_AUDIT_SNAPSHOT: RunAuditSummary = SNAPSHOT.audit;

export const ROC_CURVE_POINTS: RocPoint[] = SNAPSHOT.rocPoints;

export const BENCHMARK_CALIBRATION: CalibrationSummary = SNAPSHOT.calibration;

export const BENCHMARK_SOURCE_LABEL: string = SNAPSHOT.sourceLabel;

export const BENCHMARK_LOGS: string[] = SNAPSHOT.runLogs;

export function buildMissionPredictions(): PredictionRow[] {
  return SNAPSHOT.rows.map((row) => {
    const story = DEMO_STORY_MAP[row.sample_id];
    const evidence = story ? { ...row.evidence, demo_story: story } : { ...row.evidence };
    return {
      ...row,
      top_k: row.top_k.map((entry) => ({ ...entry })),
      evidence,
    };
  });
}
