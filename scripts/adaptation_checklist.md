# Mission 02 — Day-Of 60-Second Adaptation Checklist & 3-Minute Narrative

## 60-Second Real-Dataset Swap Protocol (Zero Core Code Edits)
1. **Update `configs/mission02.yaml` only:** Map `schema.*_col`, `taxonomy.known_classes`, `taxonomy.habitat_priors`, and `paths.manifest` to the unlocked dataset.
2. **Schema & Drift Audit (`0–15s`):** Run `python -m src.cli.predict` against a 100-row sample. Inspect `outputs/cache/run_audit.json` for dropped duplicates, missingness rates, SNR distribution, and zero-shot embedding norm drift.
3. **Safe Calibration Pass (`15–35s`):** Fit per-modality temperatures (`calibration.temperature_audio/image`) and verify `triage.known_ood_max` / `unknown_ood_min` on the validation fold so abstention stays well-calibrated without overfitting.
4. **Top-10 Mystery Queue Sanity Check (`35–50s`):** Confirm rain, wind gusts, and wet-strap lens misfires route to `ENVIRONMENTAL_NOISE` instead of flooding `UNKNOWN_CLUSTER`.
5. **Freeze Replay Cache (`50–60s`):** Run full inference, copy `outputs/preds.parquet` and `outputs/cache/*.json` into the Replay snapshot, and launch the dashboard in Offline Fallback mode for zero-downtime judging.

## 3-Minute Judge Narrative Script
- **Act 1 — Known Win (0:00–0:55):** Open `SHL_0001` (*Montecincla cachinnans*). Highlight synchronized PCEN spectrogram peak window, crisp camera-trap crop, calibrated confidence, and ecological prior alignment.
- **Act 2 — Conflict & Noise Catch (0:55–1:55):** Open `SHL_0014` (*AUDIO_VS_IMAGE* conflict) and `SHL_0028` (*wet-fern monsoon misfire*). Show why naive argmax fails and how explicit conflict flags + noise scrubbing protect discovery precision.
- **Act 3 — Novel Cluster Discovery (1:55–3:00):** Open Cluster `CLU_01` (*CANDIDATE_NOVEL_SPECIES*) in the Intelligence Map. Point to recorder-debiased separation, bootstrap stability, 4-day temporal recurrence, and cross-modal frog audio/image co-occurrence.
