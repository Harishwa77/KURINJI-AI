import {
  ClusterNoveltyType,
  ClusterSummary,
  ConflictType,
  PredictionRow,
  RunAuditSummary,
  SampleEvidence,
  ScorecardRow,
  TopKEntry,
  TriageStatus,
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

export const HABITAT_PRIOR_TABLE: Record<string, Record<string, number>> = {
  'Montecincla cachinnans': { shola_forest: 0.72, montane_grassland: 0.08, riparian_stream: 0.12, bamboo_thicket: 0.05, tea_edge_buffer: 0.03 },
  'Myophonus horsfieldii': { shola_forest: 0.24, montane_grassland: 0.02, riparian_stream: 0.66, bamboo_thicket: 0.05, tea_edge_buffer: 0.03 },
  'Martes gwatkinsii': { shola_forest: 0.64, montane_grassland: 0.08, riparian_stream: 0.14, bamboo_thicket: 0.10, tea_edge_buffer: 0.04 },
  'Sholicola major': { shola_forest: 0.78, montane_grassland: 0.03, riparian_stream: 0.13, bamboo_thicket: 0.05, tea_edge_buffer: 0.01 },
  'Nilgiritragus hylocrius': { shola_forest: 0.09, montane_grassland: 0.84, riparian_stream: 0.02, bamboo_thicket: 0.01, tea_edge_buffer: 0.04 },
  'Raorchestes signatus': { shola_forest: 0.62, montane_grassland: 0.05, riparian_stream: 0.28, bamboo_thicket: 0.04, tea_edge_buffer: 0.01 },
  'Ficedula nigrorufa': { shola_forest: 0.75, montane_grassland: 0.02, riparian_stream: 0.10, bamboo_thicket: 0.11, tea_edge_buffer: 0.02 },
  'Eumyias albicaudatus': { shola_forest: 0.68, montane_grassland: 0.04, riparian_stream: 0.15, bamboo_thicket: 0.08, tea_edge_buffer: 0.05 },
  'Trachypithecus johnii': { shola_forest: 0.66, montane_grassland: 0.04, riparian_stream: 0.12, bamboo_thicket: 0.14, tea_edge_buffer: 0.04 },
};

function makeRow(input: {
  sample_id: string;
  split: string;
  audio_present: boolean;
  image_present: boolean;
  meta_present: boolean;
  triage_status: TriageStatus;
  predicted_species: string;
  top_k: TopKEntry[];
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
  evidence: SampleEvidence;
}): PredictionRow {
  return {
    sample_id: input.sample_id,
    split: input.split,
    audio_present: input.audio_present,
    image_present: input.image_present,
    meta_present: input.meta_present,
    triage_status: input.triage_status,
    predicted_species: input.predicted_species,
    top_k_json: JSON.stringify(input.top_k),
    cal_confidence: input.cal_confidence,
    ood_score: input.ood_score,
    novelty_score: input.novelty_score,
    snr_db: input.snr_db,
    blur_score: input.blur_score,
    eco_plausibility: input.eco_plausibility,
    conflict_flag: input.conflict_flag,
    conflict_type: input.conflict_type,
    cluster_id: input.cluster_id,
    cluster_novelty_type: input.cluster_novelty_type,
    cluster_stability: input.cluster_stability,
    priority_score: input.priority_score,
    explanation_1line: input.explanation_1line,
    evidence_json: JSON.stringify(input.evidence),
    top_k: input.top_k,
    evidence: input.evidence,
  };
}

// Deterministic seeded PRNG for reproducible cluster point scatter
function mulberry32(seed: number): () => number {
  let a = seed;
  return function () {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function buildMissionPredictions(): PredictionRow[] {
  const rng = mulberry32(202602);
  const jitter = (s: number) => (rng() - 0.5) * s;

  const curated: PredictionRow[] = [
    // Act 3 Hero — Novel Cluster CLU_01 Medoid
    makeRow({
      sample_id: 'SHL_0042',
      split: 'heldout_unknown',
      audio_present: true,
      image_present: true,
      meta_present: true,
      triage_status: 'UNKNOWN_CLUSTER',
      predicted_species: 'UNCATALOGUED_TAXA',
      top_k: [
        { species: 'Raorchestes signatus', prob: 0.34 },
        { species: 'Sholicola major', prob: 0.19 },
        { species: 'Eumyias albicaudatus', prob: 0.11 },
      ],
      cal_confidence: 0.34,
      ood_score: 0.91,
      novelty_score: 0.93,
      snr_db: 11.4,
      blur_score: 0.86,
      eco_plausibility: 0.62,
      conflict_flag: false,
      conflict_type: 'NONE',
      cluster_id: 'CLU_01',
      cluster_novelty_type: 'CANDIDATE_NOVEL_SPECIES',
      cluster_stability: 0.89,
      priority_score: 0.942,
      explanation_1line:
        'Cross-modal amphibian anomaly (OOD 0.91, 4-day recurrence) forming stable debiased cluster CLU_01 outside all 10 known sub-centers.',
      evidence: {
        weights: { audio: 0.49, image: 0.39, meta: 0.12 },
        audio_conf: 0.31,
        image_conf: 0.28,
        meta_conf: 0.62,
        audio_top_species: 'Raorchestes signatus',
        image_top_species: 'Raorchestes signatus',
        peak_window_sec: [1.15, 3.05],
        occlusion_boxes: [],
        recorder_id: 'REC_NILGIRI_03',
        captured_at: '2026-10-14T21:42:00Z',
        habitat: 'shola_forest',
        season: 'post_monsoon',
        elevation_m: 2210,
        lat: 11.4024,
        lon: 76.6812,
        image_url: IMG_NOVEL_FROG,
        audio_profile: {
          call_type: 'frog_trill',
          base_freq_hz: 2640,
          peak_freq_hz: 4180,
          secondary_freq_hz: 5120,
          duration_sec: 4.5,
        },
        overlap_present: false,
        demo_story: 'novel_cluster',
        proj_raw: [-0.25, 0.34],
        proj_debiased: [0.68, 0.54],
        cluster_role: 'medoid',
        common_name: 'Candidate Amber Bush Frog',
      },
    }),

    // Act 2 Hero — Audio vs Image Multimodal Conflict
    makeRow({
      sample_id: 'SHL_0014',
      split: 'conflict',
      audio_present: true,
      image_present: true,
      meta_present: true,
      triage_status: 'REVIEW_CONFLICT_OR_LOW_CONF',
      predicted_species: 'Myophonus horsfieldii',
      top_k: [
        { species: 'Myophonus horsfieldii', prob: 0.44 },
        { species: 'Martes gwatkinsii', prob: 0.38 },
        { species: 'Sholicola major', prob: 0.08 },
      ],
      cal_confidence: 0.44,
      ood_score: 0.52,
      novelty_score: 0.41,
      snr_db: 7.8,
      blur_score: 0.49,
      eco_plausibility: 0.24,
      conflict_flag: true,
      conflict_type: 'AUDIO_VS_IMAGE',
      cluster_id: 'NONE',
      cluster_novelty_type: 'NONE',
      cluster_stability: 0.0,
      priority_score: 0.874,
      explanation_1line:
        'Modality conflict: audio matches Myophonus horsfieldii (82%) while occluded dusk image matches Martes gwatkinsii (79%).',
      evidence: {
        weights: { audio: 0.56, image: 0.29, meta: 0.15 },
        audio_conf: 0.82,
        image_conf: 0.79,
        meta_conf: 0.64,
        audio_top_species: 'Myophonus horsfieldii',
        image_top_species: 'Martes gwatkinsii',
        peak_window_sec: [0.8, 2.75],
        occlusion_boxes: [
          { x: 0.12, y: 0.06, w: 0.28, h: 0.62, label: 'wet_fern_occlusion' },
          { x: 0.64, y: 0.46, w: 0.24, h: 0.36, label: 'branch_shadow' },
        ],
        recorder_id: 'REC_NILGIRI_05',
        captured_at: '2026-10-13T05:54:00Z',
        habitat: 'shola_forest',
        season: 'post_monsoon',
        elevation_m: 2085,
        lat: 11.4188,
        lon: 76.7091,
        image_url: IMG_CIVET_OCCLUDED,
        audio_profile: {
          call_type: 'whistle',
          base_freq_hz: 1120,
          peak_freq_hz: 3150,
          secondary_freq_hz: 2420,
          duration_sec: 4.5,
        },
        overlap_present: true,
        demo_story: 'conflict_catch',
        proj_raw: [0.05, -0.14],
        proj_debiased: [-0.08, -0.05],
        common_name: 'Thrush Call / Marten Frame',
      },
    }),

    // Biology vs Habitat Conflict
    makeRow({
      sample_id: 'SHL_0063',
      split: 'conflict',
      audio_present: true,
      image_present: true,
      meta_present: true,
      triage_status: 'REVIEW_CONFLICT_OR_LOW_CONF',
      predicted_species: 'Myophonus horsfieldii',
      top_k: [
        { species: 'Myophonus horsfieldii', prob: 0.61 },
        { species: 'Nilgiritragus hylocrius', prob: 0.14 },
        { species: 'Montecincla cachinnans', prob: 0.09 },
      ],
      cal_confidence: 0.61,
      ood_score: 0.48,
      novelty_score: 0.37,
      snr_db: 6.2,
      blur_score: 0.72,
      eco_plausibility: 0.02,
      conflict_flag: true,
      conflict_type: 'BIOLOGY_VS_HABITAT',
      cluster_id: 'NONE',
      cluster_novelty_type: 'NONE',
      cluster_stability: 0.0,
      priority_score: 0.816,
      explanation_1line:
        'Habitat mismatch: riparian specialist Myophonus horsfieldii detected in dry montane_grassland (prior P=0.02).',
      evidence: {
        weights: { audio: 0.46, image: 0.41, meta: 0.13 },
        audio_conf: 0.76,
        image_conf: 0.73,
        meta_conf: 0.84,
        audio_top_species: 'Myophonus horsfieldii',
        image_top_species: 'Myophonus horsfieldii',
        peak_window_sec: [1.4, 3.2],
        occlusion_boxes: [],
        recorder_id: 'REC_NILGIRI_07',
        captured_at: '2026-10-15T06:22:00Z',
        habitat: 'montane_grassland',
        season: 'post_monsoon',
        elevation_m: 2340,
        lat: 11.3845,
        lon: 76.6422,
        image_url: IMG_WHISTLING_THRUSH,
        audio_profile: {
          call_type: 'whistle',
          base_freq_hz: 1200,
          peak_freq_hz: 3280,
          duration_sec: 4.5,
        },
        overlap_present: false,
        proj_raw: [0.32, -0.45],
        proj_debiased: [-0.42, -0.31],
        common_name: 'Malabar Whistling Thrush',
      },
    }),

    // Second Unknown Cluster CLU_02 — Montane Owlet Motif
    makeRow({
      sample_id: 'SHL_0079',
      split: 'heldout_unknown',
      audio_present: true,
      image_present: false,
      meta_present: true,
      triage_status: 'UNKNOWN_CLUSTER',
      predicted_species: 'UNCATALOGUED_TAXA',
      top_k: [
        { species: 'Sholicola major', prob: 0.27 },
        { species: 'Montecincla cachinnans', prob: 0.16 },
        { species: 'Ficedula nigrorufa', prob: 0.12 },
      ],
      cal_confidence: 0.27,
      ood_score: 0.84,
      novelty_score: 0.81,
      snr_db: 5.4,
      blur_score: 0.0,
      eco_plausibility: 0.50,
      conflict_flag: false,
      conflict_type: 'NONE',
      cluster_id: 'CLU_02',
      cluster_novelty_type: 'RECURRING_BIO_MOTIF',
      cluster_stability: 0.77,
      priority_score: 0.808,
      explanation_1line:
        'Audio-only nocturnal dual-hoot recurring across 5 nights at high-elevation shola edge; no matching visual capture yet.',
      evidence: {
        weights: { audio: 0.81, image: 0.0, meta: 0.19 },
        audio_conf: 0.29,
        image_conf: null,
        meta_conf: 0.58,
        audio_top_species: 'Sholicola major',
        image_top_species: null,
        peak_window_sec: [1.65, 3.85],
        occlusion_boxes: [],
        recorder_id: 'REC_NILGIRI_02',
        captured_at: '2026-10-16T02:18:00Z',
        habitat: 'shola_forest',
        season: 'winter_mist',
        elevation_m: 2295,
        lat: 11.4261,
        lon: 76.6780,
        image_url: null,
        audio_profile: {
          call_type: 'owlet_hoot',
          base_freq_hz: 620,
          peak_freq_hz: 940,
          duration_sec: 4.5,
        },
        overlap_present: false,
        proj_raw: [0.18, 0.28],
        proj_debiased: [0.46, -0.58],
        cluster_role: 'medoid',
        common_name: 'Nocturnal Dual-Hoot Motif',
      },
    }),

    // Known Variant / Dialect Cluster CLU_03
    makeRow({
      sample_id: 'SHL_0091',
      split: 'overlapping',
      audio_present: true,
      image_present: true,
      meta_present: true,
      triage_status: 'UNKNOWN_CLUSTER',
      predicted_species: 'UNCATALOGUED_TAXA',
      top_k: [
        { species: 'Montecincla cachinnans', prob: 0.42 },
        { species: 'Garrulax delesserti', prob: 0.21 },
        { species: 'Sholicola major', prob: 0.09 },
      ],
      cal_confidence: 0.42,
      ood_score: 0.61,
      novelty_score: 0.59,
      snr_db: 4.1,
      blur_score: 0.78,
      eco_plausibility: 0.72,
      conflict_flag: false,
      conflict_type: 'NONE',
      cluster_id: 'CLU_03',
      cluster_novelty_type: 'KNOWN_VARIANT_OR_DIALECT',
      cluster_stability: 0.74,
      priority_score: 0.712,
      explanation_1line:
        'High-altitude harmonic shift adjacent to Montecincla cachinnans (cosine sim 0.71); tagged as likely regional dialect.',
      evidence: {
        weights: { audio: 0.41, image: 0.44, meta: 0.15 },
        audio_conf: 0.44,
        image_conf: 0.69,
        meta_conf: 0.72,
        audio_top_species: 'Montecincla cachinnans',
        image_top_species: 'Montecincla cachinnans',
        peak_window_sec: [0.7, 2.5],
        occlusion_boxes: [],
        recorder_id: 'REC_NILGIRI_06',
        captured_at: '2026-10-15T07:10:00Z',
        habitat: 'shola_forest',
        season: 'post_monsoon',
        elevation_m: 2410,
        lat: 11.3910,
        lon: 76.6950,
        image_url: IMG_LAUGHINGTHRUSH,
        audio_profile: {
          call_type: 'chortle',
          base_freq_hz: 1680,
          peak_freq_hz: 3650,
          secondary_freq_hz: 2150,
          duration_sec: 4.5,
        },
        overlap_present: true,
        proj_raw: [-0.41, -0.22],
        proj_debiased: [-0.14, 0.58],
        cluster_role: 'medoid',
        common_name: 'High-Ridge Laughingthrush Variant',
      },
    }),

    // Act 1 Hero — Known Win
    makeRow({
      sample_id: 'SHL_0001',
      split: 'clean',
      audio_present: true,
      image_present: true,
      meta_present: true,
      triage_status: 'KNOWN_SPECIES',
      predicted_species: 'Montecincla cachinnans',
      top_k: [
        { species: 'Montecincla cachinnans', prob: 0.946 },
        { species: 'Sholicola major', prob: 0.029 },
        { species: 'Eumyias albicaudatus', prob: 0.011 },
      ],
      cal_confidence: 0.946,
      ood_score: 0.14,
      novelty_score: 0.11,
      snr_db: 12.8,
      blur_score: 0.89,
      eco_plausibility: 0.72,
      conflict_flag: false,
      conflict_type: 'NONE',
      cluster_id: 'NONE',
      cluster_novelty_type: 'NONE',
      cluster_stability: 0.0,
      priority_score: 0.184,
      explanation_1line:
        'Verified Montecincla cachinnans at 94.6% calibrated confidence with crisp shola branch frame and aligned habitat prior.',
      evidence: {
        weights: { audio: 0.48, image: 0.39, meta: 0.13 },
        audio_conf: 0.93,
        image_conf: 0.96,
        meta_conf: 0.72,
        audio_top_species: 'Montecincla cachinnans',
        image_top_species: 'Montecincla cachinnans',
        peak_window_sec: [0.95, 2.85],
        occlusion_boxes: [],
        recorder_id: 'REC_NILGIRI_01',
        captured_at: '2026-10-12T06:48:00Z',
        habitat: 'shola_forest',
        season: 'post_monsoon',
        elevation_m: 2140,
        lat: 11.4112,
        lon: 76.6942,
        image_url: IMG_LAUGHINGTHRUSH,
        audio_profile: {
          call_type: 'chortle',
          base_freq_hz: 1520,
          peak_freq_hz: 3420,
          duration_sec: 4.5,
        },
        overlap_present: false,
        demo_story: 'known_win',
        proj_raw: [-0.48, -0.18],
        proj_debiased: [-0.62, 0.24],
        common_name: 'Nilgiri Laughingthrush',
      },
    }),

    // Known Win 2 — Malabar Whistling Thrush
    makeRow({
      sample_id: 'SHL_0008',
      split: 'noisy',
      audio_present: true,
      image_present: true,
      meta_present: true,
      triage_status: 'KNOWN_SPECIES',
      predicted_species: 'Myophonus horsfieldii',
      top_k: [
        { species: 'Myophonus horsfieldii', prob: 0.872 },
        { species: 'Sholicola major', prob: 0.054 },
        { species: 'Eumyias albicaudatus', prob: 0.028 },
      ],
      cal_confidence: 0.872,
      ood_score: 0.22,
      novelty_score: 0.19,
      snr_db: 2.1,
      blur_score: 0.74,
      eco_plausibility: 0.66,
      conflict_flag: false,
      conflict_type: 'NONE',
      cluster_id: 'NONE',
      cluster_novelty_type: 'NONE',
      cluster_stability: 0.0,
      priority_score: 0.236,
      explanation_1line:
        'PCEN stripped stream rush noise (+2.1 dB SNR); reliability fusion leaned on sharp cobalt plumage frame (weight 0.52).',
      evidence: {
        weights: { audio: 0.34, image: 0.52, meta: 0.14 },
        audio_conf: 0.74,
        image_conf: 0.91,
        meta_conf: 0.66,
        audio_top_species: 'Myophonus horsfieldii',
        image_top_species: 'Myophonus horsfieldii',
        peak_window_sec: [1.5, 3.45],
        occlusion_boxes: [],
        recorder_id: 'REC_NILGIRI_04',
        captured_at: '2026-10-12T06:04:00Z',
        habitat: 'riparian_stream',
        season: 'monsoon',
        elevation_m: 1940,
        lat: 11.4041,
        lon: 76.7014,
        image_url: IMG_WHISTLING_THRUSH,
        audio_profile: {
          call_type: 'whistle',
          base_freq_hz: 1160,
          peak_freq_hz: 3120,
          duration_sec: 4.5,
        },
        overlap_present: false,
        proj_raw: [0.35, -0.39],
        proj_debiased: [-0.52, -0.36],
        common_name: 'Malabar Whistling Thrush',
      },
    }),

    // Act 2b Hero — Scrubbed Environmental Noise Misfire
    makeRow({
      sample_id: 'SHL_0028',
      split: 'env_noise',
      audio_present: true,
      image_present: true,
      meta_present: true,
      triage_status: 'ENVIRONMENTAL_NOISE',
      predicted_species: 'ENVIRONMENTAL_NOISE',
      top_k: [
        { species: 'ENVIRONMENTAL_NOISE', prob: 0.96 },
        { species: 'Raorchestes signatus', prob: 0.02 },
        { species: 'Sholicola major', prob: 0.01 },
      ],
      cal_confidence: 0.96,
      ood_score: 0.88,
      novelty_score: 0.14,
      snr_db: -4.6,
      blur_score: 0.14,
      eco_plausibility: 0.50,
      conflict_flag: false,
      conflict_type: 'NONE',
      cluster_id: 'NONE',
      cluster_novelty_type: 'NONE',
      cluster_stability: 0.0,
      priority_score: 0.084,
      explanation_1line:
        'Monsoon raindrop smear & wet-fern strap occlusion (-4.6 dB SNR, blur 0.14); scrubbed before clustering to prevent false species clusters.',
      evidence: {
        weights: { audio: 0.25, image: 0.28, meta: 0.47 },
        audio_conf: 0.08,
        image_conf: 0.11,
        meta_conf: 0.50,
        audio_top_species: null,
        image_top_species: null,
        peak_window_sec: [0.3, 4.1],
        occlusion_boxes: [
          { x: 0.56, y: 0.18, w: 0.41, h: 0.78, label: 'wet_fern_strap' },
        ],
        recorder_id: 'REC_NILGIRI_08',
        captured_at: '2026-10-13T16:33:00Z',
        habitat: 'shola_forest',
        season: 'monsoon',
        elevation_m: 2175,
        lat: 11.4195,
        lon: 76.6889,
        image_url: IMG_RAIN_ARTIFACT,
        audio_profile: {
          call_type: 'rain_noise',
          base_freq_hz: 400,
          peak_freq_hz: 6200,
          duration_sec: 4.5,
        },
        overlap_present: false,
        demo_story: 'noise_scrub',
        proj_raw: [0.02, 0.05],
        proj_debiased: [-0.04, 0.08],
        common_name: 'Monsoon Rain & Strap Misfire',
      },
    }),
  ];

  // Populate additional cluster members and realistic queue rows for rich interactive exploration
  const extras: PredictionRow[] = [];

  // 7 more members of CLU_01 (Candidate Novel Species)
  for (let i = 0; i < 7; i++) {
    const isBoundary = i === 6;
    const recNum = ((i + 1) % 6) + 1;
    extras.push(
      makeRow({
        sample_id: `SHL_${101 + i}`,
        split: 'heldout_unknown',
        audio_present: true,
        image_present: i < 5,
        meta_present: true,
        triage_status: 'UNKNOWN_CLUSTER',
        predicted_species: 'UNCATALOGUED_TAXA',
        top_k: [
          { species: 'Raorchestes signatus', prob: Number((0.28 + rng() * 0.12).toFixed(3)) },
          { species: 'Sholicola major', prob: 0.14 },
          { species: 'Eumyias albicaudatus', prob: 0.09 },
        ],
        cal_confidence: Number((0.29 + rng() * 0.09).toFixed(3)),
        ood_score: Number((0.79 + rng() * 0.14).toFixed(3)),
        novelty_score: Number((0.76 + rng() * 0.17).toFixed(3)),
        snr_db: Number((4.8 + rng() * 7.5).toFixed(1)),
        blur_score: i < 5 ? Number((0.64 + rng() * 0.24).toFixed(2)) : 0.0,
        eco_plausibility: 0.62,
        conflict_flag: false,
        conflict_type: 'NONE',
        cluster_id: 'CLU_01',
        cluster_novelty_type: 'CANDIDATE_NOVEL_SPECIES',
        cluster_stability: 0.89,
        priority_score: Number((0.82 + (isBoundary ? -0.09 : rng() * 0.1)).toFixed(3)),
        explanation_1line: isBoundary
          ? 'Boundary exemplar of CLU_01 sitting nearest to Raorchestes signatus manifold; confirm morphology.'
          : 'Repeats 2.6–4.2 kHz dual-pulse frog trill at night across independent recorder.',
        evidence: {
          weights: i < 5 ? { audio: 0.48, image: 0.37, meta: 0.15 } : { audio: 0.83, image: 0.0, meta: 0.17 },
          audio_conf: Number((0.26 + rng() * 0.12).toFixed(2)),
          image_conf: i < 5 ? Number((0.24 + rng() * 0.12).toFixed(2)) : null,
          meta_conf: 0.62,
          audio_top_species: 'Raorchestes signatus',
          image_top_species: i < 5 ? 'Raorchestes signatus' : null,
          peak_window_sec: [1.0 + i * 0.12, 2.8 + i * 0.12],
          occlusion_boxes: [],
          recorder_id: `REC_NILGIRI_0${recNum}`,
          captured_at: `2026-10-${13 + (i % 4)}T21:${15 + i * 6}:00Z`,
          habitat: 'shola_forest',
          season: 'post_monsoon',
          elevation_m: 2180 + i * 14,
          lat: Number((11.398 + jitter(0.025)).toFixed(4)),
          lon: Number((76.682 + jitter(0.025)).toFixed(4)),
          image_url: i < 5 ? IMG_NOVEL_FROG : null,
          audio_profile: {
            call_type: 'frog_trill',
            base_freq_hz: 2580 + i * 35,
            peak_freq_hz: 4120 + i * 25,
            secondary_freq_hz: 5050,
            duration_sec: 4.5,
          },
          overlap_present: i % 3 === 0,
          proj_raw: [jitter(0.95), jitter(0.95)],
          proj_debiased: [0.68 + jitter(0.22) + (isBoundary ? -0.14 : 0), 0.54 + jitter(0.20)],
          cluster_role: isBoundary ? 'boundary' : 'member',
          common_name: 'Candidate Amber Bush Frog',
        },
      })
    );
  }

  // 5 more members of CLU_02 (Recurring Bio Motif — nocturnal owlet)
  for (let i = 0; i < 5; i++) {
    const isBoundary = i === 4;
    extras.push(
      makeRow({
        sample_id: `SHL_${120 + i}`,
        split: 'heldout_unknown',
        audio_present: true,
        image_present: false,
        meta_present: true,
        triage_status: 'UNKNOWN_CLUSTER',
        predicted_species: 'UNCATALOGUED_TAXA',
        top_k: [
          { species: 'Sholicola major', prob: 0.25 },
          { species: 'Montecincla cachinnans', prob: 0.17 },
          { species: 'Garrulax delesserti', prob: 0.11 },
        ],
        cal_confidence: Number((0.25 + rng() * 0.08).toFixed(3)),
        ood_score: Number((0.74 + rng() * 0.12).toFixed(3)),
        novelty_score: Number((0.71 + rng() * 0.12).toFixed(3)),
        snr_db: Number((3.2 + rng() * 6.0).toFixed(1)),
        blur_score: 0.0,
        eco_plausibility: 0.50,
        conflict_flag: false,
        conflict_type: 'NONE',
        cluster_id: 'CLU_02',
        cluster_novelty_type: 'RECURRING_BIO_MOTIF',
        cluster_stability: 0.77,
        priority_score: Number((0.72 + rng() * 0.08).toFixed(3)),
        explanation_1line: 'Repeats 620–940 Hz nocturnal dual-hoot across 5 consecutive nights.',
        evidence: {
          weights: { audio: 0.80, image: 0.0, meta: 0.20 },
          audio_conf: 0.28,
          image_conf: null,
          meta_conf: 0.55,
          audio_top_species: 'Sholicola major',
          image_top_species: null,
          peak_window_sec: [1.4, 3.6],
          occlusion_boxes: [],
          recorder_id: `REC_NILGIRI_0${(i % 4) + 1}`,
          captured_at: `2026-10-${12 + i}T01:4${i}:00Z`,
          habitat: 'shola_forest',
          season: 'winter_mist',
          elevation_m: 2260 + i * 18,
          lat: Number((11.425 + jitter(0.02)).toFixed(4)),
          lon: Number((76.678 + jitter(0.02)).toFixed(4)),
          image_url: null,
          audio_profile: {
            call_type: 'owlet_hoot',
            base_freq_hz: 600 + i * 18,
            peak_freq_hz: 920 + i * 20,
            duration_sec: 4.5,
          },
          overlap_present: false,
          proj_raw: [jitter(0.9), jitter(0.9)],
          proj_debiased: [0.46 + jitter(0.21), -0.58 + jitter(0.18)],
          cluster_role: isBoundary ? 'boundary' : 'member',
          common_name: 'Nocturnal Dual-Hoot Motif',
        },
      })
    );
  }

  // 4 more members of CLU_03 (Known Variant / Dialect)
  for (let i = 0; i < 4; i++) {
    extras.push(
      makeRow({
        sample_id: `SHL_${140 + i}`,
        split: 'overlapping',
        audio_present: true,
        image_present: true,
        meta_present: true,
        triage_status: 'UNKNOWN_CLUSTER',
        predicted_species: 'UNCATALOGUED_TAXA',
        top_k: [
          { species: 'Montecincla cachinnans', prob: 0.41 },
          { species: 'Garrulax delesserti', prob: 0.22 },
          { species: 'Sholicola major', prob: 0.11 },
        ],
        cal_confidence: Number((0.40 + rng() * 0.08).toFixed(3)),
        ood_score: Number((0.58 + rng() * 0.08).toFixed(3)),
        novelty_score: Number((0.56 + rng() * 0.07).toFixed(3)),
        snr_db: Number((2.5 + rng() * 5.0).toFixed(1)),
        blur_score: Number((0.66 + rng() * 0.2).toFixed(2)),
        eco_plausibility: 0.72,
        conflict_flag: false,
        conflict_type: 'NONE',
        cluster_id: 'CLU_03',
        cluster_novelty_type: 'KNOWN_VARIANT_OR_DIALECT',
        cluster_stability: 0.74,
        priority_score: Number((0.64 + rng() * 0.07).toFixed(3)),
        explanation_1line: 'Upper-band frequency shift on laughingthrush song; high proximity to known ridge sub-center.',
        evidence: {
          weights: { audio: 0.43, image: 0.42, meta: 0.15 },
          audio_conf: 0.43,
          image_conf: 0.67,
          meta_conf: 0.72,
          audio_top_species: 'Montecincla cachinnans',
          image_top_species: 'Montecincla cachinnans',
          peak_window_sec: [0.8, 2.7],
          occlusion_boxes: [],
          recorder_id: `REC_NILGIRI_0${(i % 3) + 5}`,
          captured_at: `2026-10-${14 + i}T07:1${i}:00Z`,
          habitat: 'shola_forest',
          season: 'post_monsoon',
          elevation_m: 2390 + i * 12,
          lat: Number((11.392 + jitter(0.015)).toFixed(4)),
          lon: Number((76.696 + jitter(0.015)).toFixed(4)),
          image_url: IMG_LAUGHINGTHRUSH,
          audio_profile: {
            call_type: 'chortle',
            base_freq_hz: 1650 + i * 28,
            peak_freq_hz: 3620 + i * 22,
            duration_sec: 4.5,
          },
          overlap_present: true,
          proj_raw: [jitter(0.85), jitter(0.85)],
          proj_debiased: [-0.14 + jitter(0.18), 0.58 + jitter(0.18)],
          cluster_role: i === 3 ? 'boundary' : 'member',
          common_name: 'High-Ridge Laughingthrush Variant',
        },
      })
    );
  }

  // Known reference scatter + Missing modality + Blurred + Noise rows
  const knownPool = [
    { sp: 'Montecincla cachinnans', name: 'Nilgiri Laughingthrush', img: IMG_LAUGHINGTHRUSH, call: 'chortle' as const, center: [-0.62, 0.24], hab: 'shola_forest' },
    { sp: 'Myophonus horsfieldii', name: 'Malabar Whistling Thrush', img: IMG_WHISTLING_THRUSH, call: 'whistle' as const, center: [-0.52, -0.36], hab: 'riparian_stream' },
    { sp: 'Martes gwatkinsii', name: 'Nilgiri Marten', img: IMG_CIVET_OCCLUDED, call: 'cicada_buzz' as const, center: [-0.18, -0.58], hab: 'shola_forest' },
  ];

  for (let i = 0; i < 12; i++) {
    const k = knownPool[i % knownPool.length];
    const missImg = i === 4 || i === 10;
    const isLowConf = i === 3 || i === 8;
    const isNoise = i === 7 || i === 11;
    const snr = isNoise ? -3.8 - rng() * 1.4 : isLowConf ? -0.8 + rng() * 2.5 : 5.5 + rng() * 8.5;
    const blur = isNoise ? 0.12 + rng() * 0.08 : isLowConf ? 0.28 + rng() * 0.16 : 0.72 + rng() * 0.22;

    extras.push(
      makeRow({
        sample_id: `SHL_${201 + i}`,
        split: isNoise ? 'env_noise' : missImg ? 'missing_modality' : isLowConf ? 'blurred_occluded' : 'clean',
        audio_present: true,
        image_present: !missImg,
        meta_present: i !== 9,
        triage_status: isNoise ? 'ENVIRONMENTAL_NOISE' : isLowConf ? 'REVIEW_CONFLICT_OR_LOW_CONF' : 'KNOWN_SPECIES',
        predicted_species: isNoise ? 'ENVIRONMENTAL_NOISE' : k.sp,
        top_k: isNoise
          ? [{ species: 'ENVIRONMENTAL_NOISE', prob: 0.94 }, { species: k.sp, prob: 0.04 }]
          : [{ species: k.sp, prob: isLowConf ? 0.51 : Number((0.82 + rng() * 0.13).toFixed(3)) }, { species: 'Sholicola major', prob: 0.06 }],
        cal_confidence: isNoise ? 0.94 : isLowConf ? 0.51 : Number((0.82 + rng() * 0.13).toFixed(3)),
        ood_score: isNoise ? 0.84 : isLowConf ? 0.49 : Number((0.12 + rng() * 0.18).toFixed(3)),
        novelty_score: isNoise ? 0.12 : isLowConf ? 0.42 : Number((0.10 + rng() * 0.14).toFixed(3)),
        snr_db: Number(snr.toFixed(1)),
        blur_score: Number(blur.toFixed(2)),
        eco_plausibility: i === 9 ? 0.5 : HABITAT_PRIOR_TABLE[k.sp]?.[k.hab] ?? 0.65,
        conflict_flag: isLowConf,
        conflict_type: isLowConf ? 'LOW_SIGNAL_AMBIGUITY' : 'NONE',
        cluster_id: 'NONE',
        cluster_novelty_type: 'NONE',
        cluster_stability: 0.0,
        priority_score: isNoise ? 0.09 : isLowConf ? 0.58 : Number((0.14 + rng() * 0.12).toFixed(3)),
        explanation_1line: isNoise
          ? 'Wind gust & wet foliage occlusion below bio-energy threshold; routed out before clustering.'
          : isLowConf
          ? 'Motion blur and low SNR reduced fused confidence below 0.68 threshold; held for verification.'
          : missImg
          ? 'Image dropped (missing modality); audio-only calibrated prediction remained reliable.'
          : `Verified ${k.sp} with aligned acoustic and habitat evidence.`,
        evidence: {
          weights: missImg ? { audio: 0.82, image: 0.0, meta: 0.18 } : { audio: 0.47, image: 0.38, meta: 0.15 },
          audio_conf: isNoise ? 0.11 : Number((0.76 + rng() * 0.18).toFixed(2)),
          image_conf: missImg ? null : isNoise ? 0.10 : Number((0.72 + rng() * 0.22).toFixed(2)),
          meta_conf: i === 9 ? null : 0.68,
          audio_top_species: isNoise ? null : k.sp,
          image_top_species: missImg || isNoise ? null : k.sp,
          peak_window_sec: [0.9, 2.8],
          occlusion_boxes: isNoise || isLowConf ? [{ x: 0.58, y: 0.22, w: 0.34, h: 0.64, label: 'rain_occlusion' }] : [],
          recorder_id: `REC_NILGIRI_0${(i % 8) + 1}`,
          captured_at: `2026-10-${12 + (i % 6)}T0${6 + (i % 3)}:2${i % 9}:00Z`,
          habitat: i === 9 ? null : k.hab,
          season: 'post_monsoon',
          elevation_m: i === 9 ? null : 1960 + i * 32,
          lat: i === 9 ? null : Number((11.41 + jitter(0.06)).toFixed(4)),
          lon: i === 9 ? null : Number((76.69 + jitter(0.06)).toFixed(4)),
          image_url: missImg ? null : isNoise ? IMG_RAIN_ARTIFACT : k.img,
          audio_profile: {
            call_type: isNoise ? 'rain_noise' : k.call,
            base_freq_hz: isNoise ? 400 : 1280 + i * 40,
            peak_freq_hz: isNoise ? 6200 : 3200 + i * 30,
            duration_sec: 4.5,
          },
          overlap_present: i % 4 === 1,
          proj_raw: [jitter(1.2), jitter(1.2)],
          proj_debiased: [k.center[0] + jitter(0.24), k.center[1] + jitter(0.22)],
          common_name: isNoise ? 'Rain / Foliage Artifact' : k.name,
        },
      })
    );
  }

  return [...curated, ...extras].sort((a, b) => b.priority_score - a.priority_score);
}

export const CLUSTER_SUMMARIES: ClusterSummary[] = [
  {
    cluster_id: 'CLU_01',
    size: 8,
    stability: 0.89,
    novelty_type: 'CANDIDATE_NOVEL_SPECIES',
    max_known_similarity: 0.44,
    cross_modal_rate: 0.75,
    recurrence_days: 4,
    medoid_sample_id: 'SHL_0042',
    boundary_sample_id: 'SHL_0107',
    dominant_habitat: 'shola_forest',
    acoustic_signature: '2.6–4.2 kHz dual-pulse trill',
    summary:
      'Consistent night-time amber bush frog captures paired with distinct dual-pulse calls across 6 independent recorders over 4 consecutive nights.',
    image_url: IMG_NOVEL_FROG,
  },
  {
    cluster_id: 'CLU_02',
    size: 6,
    stability: 0.77,
    novelty_type: 'RECURRING_BIO_MOTIF',
    max_known_similarity: 0.51,
    cross_modal_rate: 0.0,
    recurrence_days: 5,
    medoid_sample_id: 'SHL_0079',
    boundary_sample_id: 'SHL_0124',
    dominant_habitat: 'shola_forest',
    acoustic_signature: '620–940 Hz nocturnal dual-hoot',
    summary:
      'High-stability audio-only motif recurring at 01:40–02:30 IST. Recommended camera-trap redeployment near REC_NILGIRI_02 ridge.',
    image_url: null,
  },
  {
    cluster_id: 'CLU_03',
    size: 5,
    stability: 0.74,
    novelty_type: 'KNOWN_VARIANT_OR_DIALECT',
    max_known_similarity: 0.71,
    cross_modal_rate: 1.0,
    recurrence_days: 4,
    medoid_sample_id: 'SHL_0091',
    boundary_sample_id: 'SHL_0143',
    dominant_habitat: 'shola_forest',
    acoustic_signature: '1.7–3.7 kHz shifted chortle',
    summary:
      'High cosine proximity to known Montecincla cachinnans sub-centers; likely an elevation-linked vocal dialect rather than an undescribed taxon.',
    image_url: IMG_LAUGHINGTHRUSH,
  },
];

export const STRESS_SCORECARD: ScorecardRow[] = [
  {
    regime: 'Clean Baseline',
    split_key: 'stress_clean',
    n_samples: 58,
    auroc: 0.984,
    fpr95: 0.042,
    abstention_accuracy: 0.966,
    known_accuracy: 0.961,
    cluster_stability: 0.91,
    delta_vs_baseline_auroc: 0.0,
  },
  {
    regime: 'Noisy (-5 to +5 dB Rain/Wind)',
    split_key: 'stress_noisy',
    n_samples: 36,
    auroc: 0.941,
    fpr95: 0.118,
    abstention_accuracy: 0.917,
    known_accuracy: 0.874,
    cluster_stability: 0.83,
    delta_vs_baseline_auroc: -0.043,
  },
  {
    regime: 'Overlapping Vocalizations',
    split_key: 'stress_overlapping',
    n_samples: 30,
    auroc: 0.936,
    fpr95: 0.132,
    abstention_accuracy: 0.900,
    known_accuracy: 0.858,
    cluster_stability: 0.74,
    delta_vs_baseline_auroc: -0.048,
  },
  {
    regime: 'Blurred & Occluded Frames',
    split_key: 'stress_blurred_occluded',
    n_samples: 28,
    auroc: 0.948,
    fpr95: 0.104,
    abstention_accuracy: 0.929,
    known_accuracy: 0.882,
    cluster_stability: 0.81,
    delta_vs_baseline_auroc: -0.036,
  },
  {
    regime: 'Missing Modality (20% Drop)',
    split_key: 'stress_missing_modality',
    n_samples: 26,
    auroc: 0.922,
    fpr95: 0.156,
    abstention_accuracy: 0.885,
    known_accuracy: 0.841,
    cluster_stability: 0.77,
    delta_vs_baseline_auroc: -0.062,
  },
  {
    regime: 'Audio/Habitat Conflicts',
    split_key: 'stress_conflict',
    n_samples: 18,
    auroc: 0.955,
    fpr95: 0.088,
    abstention_accuracy: 0.944,
    known_accuracy: 0.833,
    cluster_stability: null,
    delta_vs_baseline_auroc: -0.029,
  },
  {
    regime: 'Held-Out Unknown Species',
    split_key: 'stress_heldout_unknown',
    n_samples: 28,
    auroc: 0.962,
    fpr95: 0.079,
    abstention_accuracy: 0.929,
    known_accuracy: 0.0,
    cluster_stability: 0.86,
    delta_vs_baseline_auroc: -0.022,
  },
  {
    regime: 'Environmental Noise / Misfire',
    split_key: 'stress_env_noise',
    n_samples: 16,
    auroc: 0.971,
    fpr95: 0.061,
    abstention_accuracy: 0.938,
    known_accuracy: 0.0,
    cluster_stability: null,
    delta_vs_baseline_auroc: -0.013,
  },
];

export const RUN_AUDIT_SNAPSHOT: RunAuditSummary = {
  rows_in: 244,
  deduplicated: 4,
  rows_out: 240,
  missing_audio_pct: 9.6,
  missing_image_pct: 14.2,
  missing_meta_pct: 5.8,
  median_snr_db: 6.4,
  embedding_norm_drift: 0.031,
  config_path: 'configs/mission02.yaml',
  manifest_path: 'data/proxy/manifest.parquet',
  last_run_iso: '2026-12-19T04:58:12Z',
};

export const ROC_CURVE_POINTS: { fpr: number; tpr_fusion: number; tpr_naive: number }[] = [
  { fpr: 0.0, tpr_fusion: 0.0, tpr_naive: 0.0 },
  { fpr: 0.02, tpr_fusion: 0.68, tpr_naive: 0.31 },
  { fpr: 0.04, tpr_fusion: 0.84, tpr_naive: 0.45 },
  { fpr: 0.08, tpr_fusion: 0.95, tpr_naive: 0.59 },
  { fpr: 0.14, tpr_fusion: 0.97, tpr_naive: 0.69 },
  { fpr: 0.22, tpr_fusion: 0.985, tpr_naive: 0.77 },
  { fpr: 0.35, tpr_fusion: 0.992, tpr_naive: 0.84 },
  { fpr: 0.55, tpr_fusion: 0.996, tpr_naive: 0.91 },
  { fpr: 0.80, tpr_fusion: 0.999, tpr_naive: 0.96 },
  { fpr: 1.0, tpr_fusion: 1.0, tpr_naive: 1.0 },
];
