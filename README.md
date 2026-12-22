# Kurinji AI — Mission 02 (Ooty Hacks 2026)

> **Named after the Nilgiri flower that blooms once every 12 years, Kurinji AI surfaces the species ecosystems hide between the noise.**  
> An open-set multimodal discovery observatory uniting **SNR-gated PCEN/STFT bioacoustics**, **Laplacian sharpness & occlusion vision scoring**, **within-class residual CORAL-lite debiasing**, **K-Means++ multi-prototype sub-centers**, **temperature-calibrated Free-Energy + k-NN novelty detection**, **ecological habitat priors**, and **modality-masked cosine graph clustering** — all governed by **hard 4-way abstention** (never forced argmax) and a strict **22-column reproducible output contract**.

This application runs **100% locally / offline**. No `GEMINI_API_KEY` or external API credentials are required.

## Quick Start (Web Dashboard)

```bash
npm install
npm run dev
```

Open `http://localhost:3000`. The dashboard exposes 5 tabs (`Upload`, `Queue`, `Inspector`, `Clusters`, `Scorecard`), boots directly into the frozen **Benchmark Replay Snapshot · 102 Unique Records** (`src/data/benchmarkSnapshot.json`), and exports predictions strictly matching the mandatory 22-column contract.

### Verified Benchmark Results (`mission02_upload_benchmark.csv`)

104 input rows (2 duplicate IDs dropped → **102 unique records**), 16-D `audio_emb` / `vision_emb` columns, 5 known species, 7 splits:

- **Calibration:** `T_audio=0.65`, `T_image=1.05`, `T_meta=1.85`, ECE **`0.123 → 0.064`**, within-class residual debiasing **`74%`** shift variance reduction.
- **Auto-derived thresholds (60 clean known rows):** `knownOodMax=0.150`, `unknownOodMin=0.180`, `unknownNoveltyMin=0.160`.
- **Open-set detection:** AUROC **`0.988`**, FPR@95TPR **`0.026` (`2.6%`)** (vs naive MSP `0.944`).
- **Triage & abstention (`1.000` across all 7 splits):**
  - `train_clean` (`n=40`): `40/40 KNOWN_SPECIES`
  - `val_clean` (`n=10`): `10/10 KNOWN_SPECIES`
  - `missing_modality` (`n=8`): `8/8 KNOWN_SPECIES`
  - `noisy` (`n=12`): `10 KNOWN_SPECIES`, `2 REVIEW_CONFLICT_OR_LOW_CONF` (`UPL_0052` SNR `-2.2 dB`, `UPL_0060` SNR `2.0 dB`)
  - `conflict` (`n=8`): `8/8 REVIEW_CONFLICT_OR_LOW_CONF`
  - `env_noise` (`n=8`): `8/8 ENVIRONMENTAL_NOISE`
  - `heldout_unknown` (`n=16`): `16/16 UNKNOWN_CLUSTER`
- **Novel clusters (2 pure `CANDIDATE_NOVEL_SPECIES`, bootstrap stability `1.000`):**
  - `CLU_01`: medoid `UPL_0083`, size `8`, stability `1.000`, cross-modal `1.00`
  - `CLU_02`: medoid `UPL_0090`, size `8`, stability `1.000`, cross-modal `0.63` (includes vision-dropped audio-only rows)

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
