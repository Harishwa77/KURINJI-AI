import { ColumnMapping } from '../types/mission02';

export interface ParsedTable {
  headers: string[];
  rows: Record<string, string>[];
  fileName: string;
}

/** RFC-4180 compliant CSV parser handling quotes, escaped quotes, and CRLF/LF. */
export function parseCsvText(text: string, fileName = 'upload.csv'): ParsedTable {
  const clean = text.replace(/^\uFEFF/, '');
  const records: string[][] = [];
  let row: string[] = [];
  let field = '';
  let inQuotes = false;

  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    const next = clean[i + 1];

    if (inQuotes) {
      if (ch === '"' && next === '"') {
        field += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(field.trim());
      field = '';
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && next === '\n') i++;
      row.push(field.trim());
      if (row.some((cell) => cell !== '')) {
        records.push(row);
      }
      row = [];
      field = '';
    } else {
      field += ch;
    }
  }
  row.push(field.trim());
  if (row.some((cell) => cell !== '')) {
    records.push(row);
  }

  if (records.length === 0) {
    return { headers: [], rows: [], fileName };
  }

  const headers = records[0].map((h, idx) => h || `col_${idx + 1}`);
  const rows = records.slice(1).map((vals) => {
    const obj: Record<string, string> = {};
    headers.forEach((h, i) => {
      obj[h] = vals[i] ?? '';
    });
    return obj;
  });

  return { headers, rows, fileName };
}

/** Parse JSON array of objects or { rows: [...] } wrapper. */
export function parseJsonManifest(text: string, fileName = 'upload.json'): ParsedTable {
  const parsed = JSON.parse(text);
  const arr: Record<string, unknown>[] = Array.isArray(parsed)
    ? parsed
    : Array.isArray(parsed?.rows)
    ? parsed.rows
    : Array.isArray(parsed?.data)
    ? parsed.data
    : [];

  if (arr.length === 0) {
    return { headers: [], rows: [], fileName };
  }

  const headerSet = new Set<string>();
  arr.forEach((item) => {
    if (item && typeof item === 'object') {
      Object.keys(item).forEach((k) => headerSet.add(k));
    }
  });
  const headers = Array.from(headerSet);
  const rows = arr.map((item) => {
    const obj: Record<string, string> = {};
    headers.forEach((h) => {
      const v = item[h];
      obj[h] = v === null || v === undefined ? '' : typeof v === 'object' ? JSON.stringify(v) : String(v);
    });
    return obj;
  });
  return { headers, rows, fileName };
}

/** Smart column auto-mapper supporting BirdCLEF, Xeno-canto, iWildCam, GBIF, and Mission 02 manifests. */
export function autoDetectColumnMapping(headers: string[]): ColumnMapping {
  const find = (candidates: string[]) => {
    const lowerMap = new Map(headers.map((h) => [h.toLowerCase().trim(), h]));
    for (const c of candidates) {
      if (lowerMap.has(c)) return lowerMap.get(c)!;
    }
    for (const h of headers) {
      const hl = h.toLowerCase();
      if (candidates.some((c) => hl.includes(c))) return h;
    }
    return '';
  };

  return {
    sample_id: find(['sample_id', 'id', 'record_id', 'occurrenceid', 'gbifid', 'filename']),
    split: find(['split', 'regime', 'fold', 'subset', 'partition']),
    species_label: find(['species_label', 'primary_label', 'scientificname', 'species', 'taxon', 'label', 'class']),
    audio_path: find(['audio_path', 'audio_file', 'audio', 'wav_path', 'recording']),
    image_path: find(['image_path', 'image_file', 'image', 'photo', 'frame_path', 'file_name']),
    recorder_id: find(['recorder_id', 'device_id', 'station_id', 'camera_id', 'location_id', 'recorder', 'site']),
    captured_at: find(['captured_at', 'timestamp', 'datetime', 'eventdate', 'date', 'time']),
    habitat: find(['habitat', 'biome', 'landcover', 'ecosystem', 'vegetation']),
    season: find(['season', 'month']),
    elevation_m: find(['elevation_m', 'elevation', 'altitude', 'elev']),
    lat: find(['lat', 'latitude', 'decimallatitude']),
    lon: find(['lon', 'lng', 'longitude', 'decimallongitude']),
    snr_db: find(['snr_db', 'snr_db_truth', 'snr', 'signal_to_noise']),
    blur_score: find(['blur_score', 'blur_score_truth', 'sharpness', 'image_quality']),
    bio_energy: find(['bio_energy', 'energy', 'salience']),
    audio_emb: find(['audio_emb', 'audio_embedding', 'audio_vec', 'audio_features']),
    vision_emb: find(['vision_emb', 'image_emb', 'vision_embedding', 'visual_features', 'vision_vec']),
  };
}

/** Generate a realistic downloadable sample CSV with real high-dim embeddings + stress splits
 * so users can test the full ML training/calibration/debiasing/clustering pipeline immediately. */
export function downloadSampleBenchmarkCsv(): void {
  const rng = (() => {
    let s = 424242;
    return () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  })();
  const randn = () => {
    const u1 = Math.max(1e-7, rng());
    const u2 = rng();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  const known = [
    { name: 'Montecincla cachinnans', hab: 'shola_forest' },
    { name: 'Myophonus horsfieldii', hab: 'riparian_stream' },
    { name: 'Sholicola major', hab: 'shola_forest' },
    { name: 'Nilgiritragus hylocrius', hab: 'montane_grassland' },
    { name: 'Raorchestes signatus', hab: 'riparian_stream' },
  ];
  const unknown = [
    { name: 'unknown_amber_frog', hab: 'shola_forest' },
    { name: 'unknown_ridge_owlet', hab: 'shola_forest' },
  ];
  const recorders = ['REC_A', 'REC_B', 'REC_C', 'REC_D'];
  const dim = 16;

  const makeVec = (seedIdx: number) => {
    const v = Array.from({ length: dim }, (_, d) => {
      const band = (seedIdx * 3) % dim;
      return (d >= band && d < band + 3 ? 2.8 : 0) + Math.sin(seedIdx * 1.7 + d * 0.9) * 0.8;
    });
    const norm = Math.sqrt(v.reduce((a, b) => a + b * b, 0)) || 1;
    return v.map((x) => x / norm);
  };

  const recBias = recorders.map(() => Array.from({ length: dim }, () => randn() * 0.34));
  const protoA = new Map<string, number[]>();
  const protoV = new Map<string, number[]>();
  [...known, ...unknown].forEach((sp, i) => {
    protoA.set(sp.name, makeVec(i + 1));
    protoV.set(sp.name, makeVec(i + 7));
  });

  const normVec = (v: number[]) => {
    const n = Math.sqrt(v.reduce((a, b) => a + b * b, 0)) || 1;
    return v.map((x) => Number((x / n).toFixed(4)));
  };

  const headers = [
    'sample_id',
    'split',
    'species_label',
    'recorder_id',
    'captured_at',
    'habitat',
    'season',
    'elevation_m',
    'lat',
    'lon',
    'snr_db',
    'blur_score',
    'bio_energy',
    'audio_emb',
    'vision_emb',
  ];

  const rows: string[] = [headers.join(',')];
  let idx = 1;

  const pushRow = (opts: {
    split: string;
    label: string;
    baseAud: string;
    baseVis: string;
    hab: string;
    snr: number;
    blur: number;
    bio: number;
    noiseScale: number;
    dropAud?: boolean;
    dropVis?: boolean;
    dayOffset: number;
    recIdx: number;
  }) => {
    const rId = recorders[opts.recIdx % recorders.length];
    const bias = recBias[opts.recIdx % recorders.length];
    const aBase = protoA.get(opts.baseAud)!;
    const vBase = protoV.get(opts.baseVis)!;
    const aVec = opts.dropAud
      ? ''
      : JSON.stringify(normVec(aBase.map((x, d) => x + bias[d] + randn() * opts.noiseScale)));
    const vVec = opts.dropVis
      ? ''
      : JSON.stringify(normVec(vBase.map((x, d) => x + bias[d] * 0.8 + randn() * opts.noiseScale)));
    const day = String(10 + (opts.dayOffset % 8)).padStart(2, '0');
    const row = [
      `UPL_${String(idx++).padStart(4, '0')}`,
      opts.split,
      opts.label,
      rId,
      `2026-11-${day}T06:${String((idx * 7) % 59).padStart(2, '0')}:00Z`,
      opts.hab,
      'post_monsoon',
      String(1900 + ((idx * 37) % 520)),
      (11.38 + rng() * 0.08).toFixed(4),
      (76.66 + rng() * 0.08).toFixed(4),
      opts.snr.toFixed(1),
      opts.blur.toFixed(2),
      opts.bio.toFixed(2),
      `"${aVec.replace(/"/g, '""')}"`,
      `"${vVec.replace(/"/g, '""')}"`,
    ];
    rows.push(row.join(','));
  };

  // Known clean samples (10 per species)
  known.forEach((sp) => {
    for (let k = 0; k < 10; k++) {
      pushRow({
        split: k < 8 ? 'train_clean' : 'val_clean',
        label: sp.name,
        baseAud: sp.name,
        baseVis: sp.name,
        hab: sp.hab,
        snr: 8.5 + rng() * 6,
        blur: 0.72 + rng() * 0.22,
        bio: 0.72 + rng() * 0.22,
        noiseScale: 0.14,
        dayOffset: k,
        recIdx: k,
      });
    }
  });

  // Noisy (-4 to +3 dB)
  for (let i = 0; i < 12; i++) {
    const sp = known[i % known.length];
    pushRow({
      split: 'noisy',
      label: sp.name,
      baseAud: sp.name,
      baseVis: sp.name,
      hab: sp.hab,
      snr: -4 + rng() * 7,
      blur: 0.55 + rng() * 0.25,
      bio: 0.52 + rng() * 0.25,
      noiseScale: 0.34,
      dayOffset: i,
      recIdx: i + 1,
    });
  }

  // Conflicts (Audio vs Image & Habitat)
  for (let i = 0; i < 8; i++) {
    const s1 = known[i % known.length];
    const s2 = known[(i + 2) % known.length];
    pushRow({
      split: 'conflict',
      label: s1.name,
      baseAud: s1.name,
      baseVis: i % 2 === 0 ? s2.name : s1.name,
      hab: i % 2 === 0 ? s1.hab : 'tea_edge_buffer',
      snr: 7.2 + rng() * 4,
      blur: 0.65 + rng() * 0.2,
      bio: 0.75,
      noiseScale: 0.14,
      dayOffset: i,
      recIdx: i,
    });
  }

  // Missing modality
  for (let i = 0; i < 8; i++) {
    const sp = known[i % known.length];
    pushRow({
      split: 'missing_modality',
      label: sp.name,
      baseAud: sp.name,
      baseVis: sp.name,
      hab: sp.hab,
      snr: 9.0,
      blur: 0.8,
      bio: 0.78,
      noiseScale: 0.16,
      dropAud: i % 2 === 0,
      dropVis: i % 2 === 1,
      dayOffset: i,
      recIdx: i,
    });
  }

  // Held-out unknown clusters (2 true novel species)
  unknown.forEach((sp, uIdx) => {
    for (let k = 0; k < 8; k++) {
      pushRow({
        split: 'heldout_unknown',
        label: sp.name,
        baseAud: sp.name,
        baseVis: sp.name,
        hab: sp.hab,
        snr: 7.5 + rng() * 5,
        blur: 0.72 + rng() * 0.2,
        bio: 0.84,
        noiseScale: 0.12,
        dropVis: uIdx === 1 && k % 3 === 0,
        dayOffset: k,
        recIdx: k,
      });
    }
  });

  // Environmental noise misfires
  for (let i = 0; i < 8; i++) {
    pushRow({
      split: 'env_noise',
      label: 'ENVIRONMENTAL_NOISE',
      baseAud: known[0].name,
      baseVis: known[1].name,
      hab: 'shola_forest',
      snr: -4.8 + rng() * 2.2,
      blur: 0.11 + rng() * 0.09,
      bio: 0.16 + rng() * 0.14,
      noiseScale: 0.95,
      dayOffset: i,
      recIdx: i,
    });
  }

  // Inject 2 duplicate sample_ids to verify dedup audit
  rows.push(rows[1]);
  rows.push(rows[2]);

  const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'mission02_upload_benchmark.csv';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function downloadEmptyTemplateCsv(): void {
  const headers =
    'sample_id,split,species_label,audio_path,image_path,recorder_id,captured_at,habitat,season,elevation_m,lat,lon,snr_db,blur_score,bio_energy';
  const examples = [
    'REC_0001,train_clean,Montecincla cachinnans,bird1.wav,bird1.jpg,STATION_01,2026-12-01T06:30:00Z,shola_forest,post_monsoon,2140,11.4102,76.6950,10.5,0.86,0.82',
    'REC_0002,heldout_unknown,unknown_sp_01,frog_night.wav,frog_night.jpg,STATION_02,2026-12-02T21:15:00Z,shola_forest,post_monsoon,2210,11.4024,76.6812,9.2,0.81,0.79',
    'REC_0003,env_noise,ENVIRONMENTAL_NOISE,rain_misfire.wav,rain_misfire.jpg,STATION_03,2026-12-02T16:40:00Z,shola_forest,monsoon,2175,11.4195,76.6889,-4.1,0.14,0.18',
  ];
  const blob = new Blob([[headers, ...examples].join('\n')], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'mission02_manifest_template.csv';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
