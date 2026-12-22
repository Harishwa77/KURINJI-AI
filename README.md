# Kurinji AI — Mission 02 (Ooty Hacks 2026)

> **Named after the Nilgiri flower that blooms once every 12 years, Kurinji AI surfaces the species ecosystems hide between the noise.**  
> An open-set multimodal discovery observatory uniting **SNR-gated PCEN/STFT bioacoustics**, **Laplacian sharpness & occlusion vision scoring**, **within-class residual CORAL-lite debiasing**, **K-Means++ multi-prototype sub-centers**, **temperature-calibrated Free-Energy + k-NN novelty detection**, **ecological habitat priors**, and **modality-masked cosine graph clustering** — all governed by **hard 4-way abstention** (never forced argmax) and a strict **22-column reproducible output contract**.

This application runs **100% locally / offline** on **your uploaded data only**. It ships with **no bundled demo or benchmark rows**, and requires no `GEMINI_API_KEY` or external API credentials.

## Quick Start (Web Dashboard)

```bash
npm install
npm run dev
```

Open `http://localhost:3000`. The dashboard exposes 5 tabs (`Upload`, `Queue`, `Inspector`, `Clusters`, `Scorecard`), opens directly on **Upload** with clean empty states across all views, and exports predictions strictly matching the mandatory 22-column contract.

### Upload-First Workflow

1. Download the blank header-only manifest template (`kurinji_manifest_template.csv`) from the **Upload** tab if you need a reference schema.
2. Upload a real CSV or JSON ecological manifest (supports inline `audio_emb` / `vision_emb` JSON arrays, or arbitrary class counts and embedding dimensions) and/or attach local audio files (`.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a`) and camera-trap images (`.jpg`, `.png`, `.webp`).
3. Run the client-side pipeline directly in your browser. It deduplicates records, learns empirical habitat priors strictly from labeled rows (when present), extracts acoustic/visual quality signals, calibrates per-modality temperatures, performs 4-way open-set triage, and clusters recurring unknowns.
4. Review prioritized detections in **Queue**, inspect multimodal evidence and spectrograms in **Inspector**, examine bootstrap-validated clusters in **Clusters**, and analyze open-set metrics and live biodiversity trends in **Scorecard**.
5. Export the full 22-column CSV directly from the top bar.

### Key Open-Set & Phase-2 Safeguards

- Per-modality temperature scaling enforces a floor of `T >= 0.65` so compact embeddings are not over-sharpened.
- Biological novelty is gated by signal integrity (`bioIntegrity` & `snrIntegrity`) so degraded rain/noise recordings cannot claim a new species.
- Triage order evaluates `ENVIRONMENTAL_NOISE` → `UNKNOWN_CLUSTER` (guarded against high-confidence contradictory audio/image known-species pairs `min(aConf, vConf) >= 0.8`) → explicit conflicts (`REVIEW_CONFLICT_OR_LOW_CONF`) → `KNOWN_SPECIES` → low-signal abstention.
- Sparse-label & no-label modes: if fewer than **6** clean labeled known rows exist (or no labels are provided), the pipeline falls back to config thresholds with an explicit log warning and still emits the strict 22-column contract.
- Missing modalities use per-modality masked cosine similarity (no zero-padding dilution) before average-linkage cosine graph clustering (`cosineEdgeThreshold=0.56`, `minClusterSize=3`, `subcentersPerClass=3`).

## Python CLI Pipeline

Install Python dependencies (`numpy`, `pandas`, `pyyaml`, `scikit-learn`, `pyarrow`):

```bash
pip install -r requirements.txt
```

Run inference on your manifest CSV using `configs/mission02.yaml`:

```bash
python -m src.cli.predict \
  --manifest <your_manifest.csv> \
  --config configs/mission02.yaml \
  --out outputs/preds.parquet \
  --cache outputs/cache
```

## Mandatory 22-Column Output Contract

`sample_id, split, audio_present, image_present, meta_present, triage_status, predicted_species, top_k_json, cal_confidence, ood_score, novelty_score, snr_db, blur_score, eco_plausibility, conflict_flag, conflict_type, cluster_id, cluster_novelty_type, cluster_stability, priority_score, explanation_1line, evidence_json`
