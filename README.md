# Beyond the Canopy — Mission 02 (Ooty Hacks 2026)

Multimodal open-set biodiversity triage, nuisance-free unknown-species clustering, and ecological plausibility verification.

This application runs **100% locally / offline**. No `GEMINI_API_KEY` or external API credentials are required.

## Quick Start (Web Dashboard)

```bash
npm install
npm run dev
```

Open `http://localhost:3000`. The dashboard exposes 5 tabs (`Upload`, `Queue`, `Inspector`, `Clusters`, `Scorecard`) and exports predictions strictly matching the mandatory 22-column contract.

### Built-in Benchmark CSV

On the **Upload** tab, download the deterministic `mission02_upload_benchmark.csv` dataset (104 rows including 2 duplicate IDs → 102 unique rows, 16-D `audio_emb` and `vision_emb` columns, 5 known species, 7 splits including `heldout_unknown`, `conflict`, `missing_modality`, `noisy`, and `env_noise`), then run the pipeline live in the browser.

- Per-modality temperature scaling enforces a floor of `T >= 0.65` so compact embeddings are not over-sharpened.
- Open-set thresholds (`knownOodMax`, `unknownOodMin`, `unknownNoveltyMin`) are auto-derived strictly from clean labeled known rows (never touching unknown/noise rows, `split`, or `sample_id`) and displayed in **Scorecard → Calibration Telemetry**.
- Triage order evaluates `ENVIRONMENTAL_NOISE` → `UNKNOWN_CLUSTER` → modality/habitat conflicts (`REVIEW_CONFLICT_OR_LOW_CONF`) → `KNOWN_SPECIES` → low-signal abstention.
- Missing modalities are handled with per-modality masked cosine similarity (no zero-padding dilution) before cosine graph clustering.

## Python CLI Pipeline

Install Python dependencies (`numpy`, `pandas`, `pyyaml`, `scikit-learn`, `pyarrow`):

```bash
pip install -r requirements.txt
```

Run inference on the benchmark manifest using the `mission02_benchmark` preset:

```bash
python -m src.cli.predict \
  --manifest mission02_upload_benchmark.csv \
  --config configs/mission02.yaml \
  --preset mission02_benchmark \
  --out outputs/preds.parquet \
  --cache outputs/cache
```

(Or pass `--config configs/mission02_benchmark.yaml` directly.)

## Mandatory 22-Column Output Contract

`sample_id, split, audio_present, image_present, meta_present, triage_status, predicted_species, top_k_json, cal_confidence, ood_score, novelty_score, snr_db, blur_score, eco_plausibility, conflict_flag, conflict_type, cluster_id, cluster_novelty_type, cluster_stability, priority_score, explanation_1line, evidence_json`
