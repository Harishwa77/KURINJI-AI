import { PredictionRow } from '../types/mission02';
import { MANDATORY_COLUMNS } from './missionData';

function escapeCsvCell(value: unknown): string {
  const s = String(value ?? '');
  if (s.includes(',') || s.includes('"') || s.includes('\n')) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function exportPredictionsCsv(rows: PredictionRow[], filename = 'preds_mission02.csv'): void {
  const header = MANDATORY_COLUMNS.join(',');
  const body = rows.map((row) =>
    MANDATORY_COLUMNS.map((col) => escapeCsvCell(row[col as keyof PredictionRow])).join(',')
  );
  const csv = [header, ...body].join('\n');
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
