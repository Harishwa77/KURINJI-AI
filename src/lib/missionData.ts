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

/** Default empty prior map — empirical Laplace-smoothed priors are learned strictly from uploaded labeled data. */
export const HABITAT_PRIOR_TABLE: Record<string, Record<string, number>> = {};
