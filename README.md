# tVNS-Sleep: Slow-Oscillation × Sleep-Spindle Coupling Analysis

Analysis code for the M.S. thesis
**"Transcutaneous vagus nerve stimulation modulates slow-oscillation to sleep-spindle coupling during NREM sleep"**
(Jeyoon Lee).

The study uses a within-subject design: each participant contributes four whole-night lab visits (Orders 1–4). Orders 1–3 apply active tcVNS during a "stimulation" block; Order 4 is a matched sham night. All EEG-based results in the thesis are reproducible from raw CSV → figure/table with the scripts below.

- Language: Python 3.11
- Core deps: `mne`, `numpy`, `pandas`, `scipy`, `statsmodels`, `neurokit2`, `fooof`, `pyarrow` (see `requirements.txt`)
- EEG utils: separate submodule at [`utils/eeg_utils`](utils/eeg_utils) → https://github.com/Jeyoon-Lee/eeg_utils

---

## 1. Setup

```bash
git clone --recurse-submodules https://github.com/Jeyoon-Lee/tVNS_SOSpindle.git
cd tVNS_SOSpindle
python -m venv .venv
.venv\Scripts\activate       # (Windows)   or   source .venv/bin/activate
pip install -r requirements.txt
```

If cloned without `--recurse-submodules`:

```bash
git submodule update --init --recursive
```

---

## 2. Data layout

Not versioned (see `.gitignore`). The scripts expect:

```
Raw_data/            # per-subject folders with EEG CSV, ECG CSV, sleep hypnogram
Data/
  Recording_metadata.xlsx           # subject × visit metadata (ID, Order, condition, paths, BadChannels, epo_use_flag, ...)
  TB/                               # per-experiment cached DBs & result tables
    TB_Power_Sleep_DB.parquet
    TB_SOSpindle_180_DB.parquet
    TB_HRV_stage_matched_DB.parquet
    ...
figures/            # all plot outputs land here
```

`Recording_metadata.xlsx` is the single source of truth for what session goes where. Every script that iterates over sessions reads this file and filters by `epo_use_flag == 1`.

---

## 3. Pipeline — in thesis order

Each block lists (1) what the thesis section covers, (2) the script(s), (3) the artifact it produces. Run top-to-bottom on a fresh clone.

### 3.1 Preprocessing — raw signal to sleep-staged, cleaned epochs

Thesis: *Methods — EEG preprocessing*

- **`EEG_Preprocessing.ipynb`**
  Three-pass pipeline per session:
  1. CSV → `_raw.fif` (channel mapping, montage, sfreq)
  2. Filter (bandpass, notch harmonics) + reference; produces `_raw_fil.fif`
  3. ICA artifact rejection → YASA sleep staging → epoch construction → `_raw_fin.fif` + `_epo.fif`

  Bad-segment annotations (`BAD_Amp`, `BAD_Delta`) are written back onto every raw at this stage; downstream detectors use them as masks.

- **`EEG_clean_noise_harmonics.m`** — MATLAB helper for the ECG-line-noise cleanup step (called from the notebook).

- **`EEG_overview_info.ipynb`** — pre-registration/exploration notebook: channel counts, drop-outs, session inventory.

Output: cleaned `_raw_fin.fif` and stage-tagged `_epo.fif` per session.

### 3.2 Feature databases — Power and SO-Spindle coupling

Thesis: *Methods — spectral & coupling metrics*

- **`EEG_Compute_measures.ipynb`**
  - Cell "Compute Power" → per (ID × Order × stage × sleep × ch × band): absolute + normalized band power, aperiodic offset/exponent → `Data/TB/TB_Power_Sleep_DB.parquet`.
  - Cell "SO-Spindle Coupling" → per (ID × Order × stage × ch): `n_SO`, `n_spindle`, `n_coupled`, `coupled_ratio`, `MRL`, `mean_phase_deg`, N2 `duration_sec`. Up-state window is ±90° of the SO phase (encoded as `up_state_window_deg=180`). Output: `Data/TB/TB_SOSpindle_180_DB.parquet`.

These two parquets are the base tables that every downstream analysis reads.

### 3.3 Per-event extract scripts — SO- and spindle-locked caches

Thesis: *Methods — per-event pooling* (feeds the reviewer-response supplementary analyses)

Run in this order — later scripts depend on earlier caches:

1. **`get_SO_upstate_extract.py`** — per-SO up-state slope, up-state duration (rise & zero-crossing), trough/peak amplitude for parietal P3/P4.
   → `Data/TB/TB_SO_upstate_events.pkl` + `TB_SO_upstate_session.csv`
2. **`get_F1_filtered_spindle.py`** — for each coupled SO, computes the coupled spindle's peak frequency (Welch ±0.5 s around the spindle peak).
   → `Data/TB/TB_F1_filtered_spindle.pkl`
3. **`get_F1_threshold.py`** — merges (1) and (2) into a per-SO CSV with columns `ID, Order, stage, ch, amp_uV, coupled, dur_min`. This is the input for the R3 tertile analyses.
   → `Data/TB/TB_F1_threshold_per_SO_event.csv`
4. **`extract_master_COUPLED.py`** — per-session SO-trough-locked broadband epochs for **coupled** events only, at parietal channels; adds ERP-smoothness QC (mean trial-to-mean Pearson r).
   → `Data/TB/TB_master_COUPLED.pkl`
5. **`extract_envelope_locked_SO.py`** — pooled SO-trough-locked epochs across all sessions, split into ALL / COUPLED / UNCOUPLED. Consumed by the grand-average method figure and R2 TFR overlay.
   → `Data/TB/TB_envelope_deep_check.pkl`

### 3.4 Method figures

Thesis: *Figure 2 — SO/spindle detection illustration; Figure 3a — grand-average SO*

- **`Method_SOspindle_detection_figure.py`** — 3-panel: (A) single N2 window with SO marks and coupled/uncoupled spindle shading; (B) grand-average SO waveform locked to trough; (C) spindle detection QC.
- **`Method_grandavg_SO_spindle.py`** — grand-average SO waveform + coupled-vs-uncoupled overlay (Fig 3a-equivalent), using the envelope cache from 3.3(5).

### 3.5 Main statistical model — acute tVNS effect

Thesis: *Results — Acute effect of tVNS on SO-spindle coupling* (main text, primary claim)

- **`SOSpindle_acute_LMM_contrast.py`** — LMM per (metric × ch):
  `metric ~ C(stage, Treatment('baseline'))` with random intercept per subject, over Orders 1–3 (tVNS visits, Order 4 sham excluded). Metrics: `coupled_ratio`, `MRL`, `spindle_density`, `SO_density`. FDR (BH) per (metric × term). Also produces the contrast `recovery 1 − stimulation 1` for persistence.
  Outputs: `TB_SOSpindle_acute_LMM_results.csv`, `TB_SOSpindle_acute_contrast_results.csv`.
- **`SOSpindle_acute_LMM_contrast_plot.py`** — topographic rendering of the LMM z-map and FDR-significant channels for each (metric × term).

### 3.6 Sham-night internal control

Thesis: *Results — Sham night internal analysis*

- **`SOSpindle_acute_sham_LMM.py`** — same LMM restricted to Order 4 only. Confirms that the sham "stimulation" block alone produces no significant coupling shift.
  Output: `TB_SOSpindle_sham_LMM_results.csv`.
- **`SOSpindle_sham_interaction_LMM_roi.py`** — ROI-level companion on difference scores (`diff = stage − baseline`, computed within Order): sham-only `diff ~ 1 + (1|ID)`, and the tVNS-vs-sham interaction `diff ~ C(Condition) + (1|ID)`. FDR per (metric, stage).
  Outputs: `TB_SOSpindle_180_sham_LMM_roi_v2_results.csv`, `TB_SOSpindle_180_sham_contrast_roi_v2_results.csv`, `TB_SOSpindle_180_interaction_LMM_roi_v2_results.csv`.
  **Required before 3.7** — the combined figure reads the interaction CSV.

### 3.7 Combined main figure

Thesis: *Figure 4 — main SO-spindle results*

- **`SOSpindle_combined_figure.py`** — 4-panel composite: parietal `coupled_ratio` boxes across Orders × stages, `MRL` boxes, cross-channel topo of the tVNS effect, and paired sham comparison.
  Inputs: `TB_SOSpindle_180_DB.parquet` (panels A/B/C are recomputed fresh from it — the per-channel CSVs from 3.5 / 3.6 are *not* read, they predate the `_180_` DB) and `TB_SOSpindle_180_interaction_LMM_roi_v2_results.csv` from 3.6 for the Panel D Parietal statistics. **Run `SOSpindle_sham_interaction_LMM_roi.py` first.**

### 3.8 Reviewer-response supplementary — robustness & mechanism

These scripts address the review questions ("R1 baseline drift", "R2 specificity", "R3 amplitude tertile"). Rerun the extract scripts in 3.3 first if those caches are missing.

**R1 — baseline consistency (does the tVNS effect ride on baseline drift?)**
- **`SOSpindle_baseline_diff_cLMM_roi.py`** — ROI-level categorical-Order LMM at baseline, `metric ~ C(Order, ref=1) + (1|ID)`; primary test is the omnibus Wald χ², with pairwise contrasts as follow-up.
  Outputs: `TB_SOSpindle_baseline_diff_cLMM_roi_{results,pairwise,omnibus}.csv`. **Required before the plot below.**
- **`SOSpindle_baseline_consistency_plot.py`** — parietal `coupled_ratio` at baseline across Orders 1–4; the Wald χ² omnibus in the figure title is read from `..._roi_omnibus.csv` (n.s. expected).
  Note: Rerunning on the current DB keeps the conclusion (0/20 omnibus tests FDR-significant) but shifts the numbers — e.g. `coupled_ratio` × Parietal: thesis χ²(3)=0.438, p=0.932, n=46 → current χ²(3)=0.115, p=0.990, n=47.

**R2 — specificity (is the coupling reallocation independent of oscillation power?)**
- **`specificity_forest_plot.py`** — 11-metric forest of Cohen's d (tVNS vs sham at stim 1, parietal): SO-referenced counts/densities, spindle-referenced counts/densities, `MRL`, `coupled_ratio`, `coupled_spindle_ratio`. Only coupling ratios / MRL survive FDR → supports specificity.
- **`Parietal_TFR_plot.py`** — coupled SO-trough-locked TFR (paired tVNS vs sham subjects at stim 1); cluster-based permutation test on the full TFR plus focal sigma × up-state Wilcoxon. No sigma cluster → power in the coupled window is not the driver of the coupling change.

**R3 — SO-amplitude tertile (is the increase concentrated in medium SOs, as predicted?)**
- **`tertile_normalized_GEE.py`** — per-tertile GEE `coupled_int ~ Condition` clustered by ID with binomial link; FDR across tertiles.
- **`tertile_paired_plot.py`** — subject-paired sham→tVNS slope-plot per tertile with FDR stars.

**Brain–behavior sign concordance (R3-adjacent)**
- **`SOSpindle_sign_concordance.py`** — for the two brain metrics with a significant tVNS effect (parietal `coupled_ratio` @ stim 1, parietal `spindle_density` @ recovery 1), tests within-subject sign concordance with the questionnaire change (Δpre-post).
- **`SOSpindle_sign_concordance_plot.py`** — 2×2 concordance figure.

### 3.9 Confound audit — N2 duration

Thesis: *Discussion — Confound analyses / Supplementary*

- **`check_N2_duration.py`** — per Order × stage N2 durations, within-subject paired tests (O1 vs O2/O3/O4 stim 1), Δ(stim − baseline), correlation duration ↔ count (Spearman ρ). Detailed numeric summary in [`RESULTS_HRV_N2duration.md`](RESULTS_HRV_N2duration.md).

### 3.10 Physiological validation — HRV

Thesis: *Results — Stimulation efficacy (HRV)* / Supplementary

Sleep-stage-matched HRV: only compare RR windows that fall inside the same sleep stage (N2), removing sleep-depth confound.

1. **`HRV_1_ECG_QC.py`** — ECG quality-control pass; flags sessions with unusable R-peak detection.
2. **`HRV_2_compute_stage_matched.py`** — per (ID × Order × Condition × phase × sleep_stage): time-domain HRV (RMSSD, SDNN, MeanNN, pNN50), best-effort frequency-domain HRV; enforces `n_RR ≥ 15`, `RMSSD ≤ 200 ms`, `SDNN ≤ 200 ms`.
   → `Data/TB/TB_HRV_stage_matched_DB.parquet`
3. **`HRV_3_analysis_stage_matched.py`** — (A) between-condition Mann-Whitney U at each phase; (B) within-condition paired Wilcoxon across BL/Stim/Rec. Two figures (BL→Stim overlay; BL→Stim→Rec trajectory).
   → `Data/TB/TB_HRV_N2matched_stats.csv`, `figures/TB_HRV_N2matched_*.png`

Complete numeric readout (with interpretation & caveats) in [`RESULTS_HRV_N2duration.md`](RESULTS_HRV_N2duration.md).

### 3.11 Questionnaire

Thesis: *Results — Subjective sleep quality*

- **`Quest_plot.py`** — PSQI / ISI / ESS radar chart + violin plots. sham session identified by `SurveyWave == 3` for the TB cohort. Paired t-test & LMM post-hoc annotations.

---

## 4. Reproducing the thesis end-to-end

Assuming `Raw_data/` and `Data/Recording_metadata.xlsx` are in place:

```bash
# 3.1 preprocessing (long — hours; parallelizable per session)
jupyter nbconvert --to notebook --execute EEG_Preprocessing.ipynb

# 3.2 base DBs
jupyter nbconvert --to notebook --execute EEG_Compute_measures.ipynb

# 3.3 extract per-event caches
python get_SO_upstate_extract.py
python get_F1_filtered_spindle.py
python get_F1_threshold.py
python extract_master_COUPLED.py
python extract_envelope_locked_SO.py

# 3.4 method figures
python Method_SOspindle_detection_figure.py
python Method_grandavg_SO_spindle.py

# 3.5 - 3.7 main results
python SOSpindle_acute_LMM_contrast.py
python SOSpindle_acute_LMM_contrast_plot.py
python SOSpindle_acute_sham_LMM.py
python SOSpindle_sham_interaction_LMM_roi.py   # required by the combined figure
python SOSpindle_combined_figure.py

# 3.8 supplementary
python SOSpindle_baseline_diff_cLMM_roi.py     # required by the plot below
python SOSpindle_baseline_consistency_plot.py
python specificity_forest_plot.py
python Parietal_TFR_plot.py
python tertile_normalized_GEE.py
python tertile_paired_plot.py
python SOSpindle_sign_concordance.py
python SOSpindle_sign_concordance_plot.py

# 3.9 confound
python check_N2_duration.py

# 3.10 HRV
python HRV_1_ECG_QC.py
python HRV_2_compute_stage_matched.py
python HRV_3_analysis_stage_matched.py

# 3.11 questionnaire
python Quest_plot.py
```

---

## 4b. Known limitations

- **`exp_type = 'TB+VIP'` does not run.** 

- **Notebooks are not part of the smoke test.** `EEG_Preprocessing.ipynb` and
  `EEG_Compute_measures.ipynb` take hours and regenerate `Data/` from scratch; every
  `.py` script in section 4 was verified to run end-to-end against the shipped
  `Data/` caches.

- **Cache-skip behaviour.** The 3.3 extract scripts return early when their output
  `.pkl` already exists. Delete the cache to force a recompute.

## 5. Repository map

```
tVNS_SOSpindle/
├── EEG_Preprocessing.ipynb        # 3.1
├── EEG_Compute_measures.ipynb     # 3.2
├── EEG_overview_info.ipynb        # data inventory (exploratory)
├── EEG_clean_noise_harmonics.m    # MATLAB helper for line-noise cleanup
│
├── get_SO_upstate_extract.py      # 3.3-1
├── get_F1_filtered_spindle.py     # 3.3-2
├── get_F1_threshold.py            # 3.3-3
├── extract_master_COUPLED.py      # 3.3-4
├── extract_envelope_locked_SO.py  # 3.3-5
│
├── Method_SOspindle_detection_figure.py   # 3.4
├── Method_grandavg_SO_spindle.py          # 3.4
│
├── SOSpindle_acute_LMM_contrast.py        # 3.5
├── SOSpindle_acute_LMM_contrast_plot.py   # 3.5
├── SOSpindle_acute_sham_LMM.py            # 3.6
├── SOSpindle_sham_interaction_LMM_roi.py  # 3.6 (ROI + interaction; feeds 3.7)
├── SOSpindle_combined_figure.py           # 3.7
│
├── SOSpindle_baseline_diff_cLMM_roi.py    # 3.8 (R1; feeds the plot below)
├── SOSpindle_baseline_consistency_plot.py # 3.8 (R1)
├── specificity_forest_plot.py             # 3.8 (R2)
├── Parietal_TFR_plot.py                   # 3.8 (R2)
├── tertile_normalized_GEE.py              # 3.8 (R3)
├── tertile_paired_plot.py                 # 3.8 (R3)
├── SOSpindle_sign_concordance.py          # 3.8 (brain-behavior)
├── SOSpindle_sign_concordance_plot.py     # 3.8 (brain-behavior)
│
├── check_N2_duration.py                   # 3.9
│
├── HRV_1_ECG_QC.py                        # 3.10
├── HRV_2_compute_stage_matched.py         # 3.10
├── HRV_3_analysis_stage_matched.py        # 3.10
│
├── Quest_plot.py                          # 3.11
│
├── utils/eeg_utils/                       # git submodule
│   ├── eeg_io.py             # CSV → mne.Raw
│   ├── eeg_preprocess.py     # filter / ICA / staging / epoching / bad-segment mask
│   ├── eeg_analysis.py       # PSDAnalyzer, FCAnalyzer, FDR helpers
│   ├── SO_Spindle_coupling.py# detect_SOs, detect_spindles, detect_coupling, extract_coupling_epochs
│   ├── sleep_staging.py      # YASA wrapper
│   ├── config.py             # EEG_CFG (band edges, channel names, ROI defs)
│   ├── utils.py              # group_consecutive, misc helpers
│   └── viz.py                # plot_topo, plot_hypnogram, plot_cluster_topo
│
├── RESULTS_HRV_N2duration.md              # detailed numeric summary (HRV + N2 duration)
├── exploration/                           # NOT part of the thesis; earlier drafts / dead-end analyses
├── figures/                               # all figure outputs (ignored by git)
├── Data/                                  # all DBs and result CSVs (ignored)
├── Raw_data/                              # source data (ignored)
├── requirements.txt
└── .gitmodules
```

The `exploration/` folder is retained for provenance but nothing there is referenced by the thesis; treat it as read-only history.
