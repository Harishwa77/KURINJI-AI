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

export function downloadEmptyTemplateCsv(): void {
  const headers =
    'sample_id,split,species_label,audio_path,image_path,recorder_id,captured_at,habitat,season,elevation_m,lat,lon,snr_db,blur_score,bio_energy,audio_emb,vision_emb';
  const blob = new Blob([`${headers}\n`], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'kurinji_manifest_template.csv';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
