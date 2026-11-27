# Smog Net: Strictly Causal Evaluation of a Multimodal Ensemble for PM2.5 Forecasting Under Telemetry Degradation in Delhi-NCR

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10.11](https://img.shields.io/badge/python-3.10.11-blue.svg)](https://www.python.org/downloads/release/python-31011/)

> **Phase 2 Release Notice:** This repository hosts the scientifically validated, strictly causal **Phase 2** implementation, verified results ledger (`results/FINAL_RESULTS_LEDGER.csv`), genuine six-city NASA POWER MERRA-2 reanalysis datasets, and final manuscript (`paper/main_final.pdf`). Phase 2 supersedes earlier Phase 1 scripts and metrics (which used bidirectional pre-split interpolation, blocked `KFold` stacking, and placeholder transfer meteorology).

---

## Research Overview

Forecasting daily fine particulate matter ($\text{PM}_{2.5}$) in the Delhi National Capital Region (Delhi-NCR) is complicated by severe winter boundary-layer stagnation, post-monsoon agricultural crop-residue burning in upwind Punjab and Haryana, and frequent monitoring telemetry outages. We evaluate **Smog Net**, a seven-learner multimodal stacking ensemble combining three tree-based models, a tabular neural network, and three 14-day sequence networks via a non-negative Ridge meta-learner ($\alpha = 10.0$), under strictly causal protocols across 2015–2020 daily records:

- **Strictly causal preprocessing:** Forward-only gap filling (`ffill(limit=3)`) with training-only 25th-percentile inversion thresholds, training-only medians, and training-only `StandardScaler` applied identically to both the 37-feature tabular pipeline and the 14-day $\times$ 18-channel sequence pipeline.
- **Strictly chronological OOF stacking:** Five-split expanding-window `TimeSeriesSplit` out-of-fold (OOF) predictions with a **14-day temporal embargo** (`gap=14`) preventing sequence-window overlap, and internal 15% prefix early stopping for all PyTorch base learners.
- **Telemetry degradation & statistical rigor:** 50 Monte Carlo random dropout masks (0%, 10%, 25%, 50%) and 5 jointly masked structured outage scenarios evaluated on the fixed 301-day holdout using day-level **Newey–West HAC Diebold–Mariano tests ($L = 5$)** with **Holm–Bonferroni** multiple-comparison adjustment, plus split conformal prediction intervals.
- **Consistent 7-learner multi-horizon evaluation:** $t+1$, $t+3$, and $t+7$ day expanding walk-forward validation using the identical causal seven-learner architecture alongside persistence and tuned XGBoost.
- **NASA FIRMS satellite active-fire ablation:** 113,545 daily-aligned MODIS Standard Processing (`MODIS_SP`) active-fire detections over Punjab and Haryana, evaluated via a three-model causal XGBoost ablation and TreeSHAP model-based prediction contrast.
- **Six-city geographical transfer:** Evaluated with genuine city-specific NASA POWER MERRA-2 daily meteorological reanalysis (2,009 days, zero missing values per city) across Gurugram, Lucknow, Patna, Hyderabad, Bengaluru, and Chennai.

---

## Final Verified Phase 2 Results

All values below are cross-checked directly against [`results/FINAL_RESULTS_LEDGER.csv`](results/FINAL_RESULTS_LEDGER.csv) and [`reproducibility/phase2_causal_results.json`](reproducibility/phase2_causal_results.json).

| Experiment | Final Verified Phase 2 Result |
|---|---:|
| **Smog Net walk-forward RMSE (5-fold, 2016–2020)** | **44.81 ± 15.60 µg/m³** ($R^2 = 0.700 \pm 0.116$) |
| **Tuned XGBoost walk-forward RMSE** | **44.83 ± 18.01 µg/m³** ($R^2 = 0.702 \pm 0.133$) |
| **Persistence walk-forward RMSE** | **41.02 ± 7.48 µg/m³** ($R^2 = 0.741 \pm 0.036$) |
| **Fixed-holdout Smog Net RMSE ($n = 301$ days)** | **42.10 µg/m³** ($R^2 = 0.767$) |
| **Fixed-holdout Tuned XGBoost RMSE ($n = 301$ days)** | **39.76 µg/m³** ($R^2 = 0.792$; HAC DM $p = 0.411$, n.s.) |
| **50% dropout advantage over median-imputed XGBoost** | **+3.49 ± 0.29 µg/m³** (unadjusted HAC $p = 0.048$) |
| **Holm-adjusted 50% dropout $p$-value (vs. imputed XGBoost)** | **$p = 0.144$ (not statistically significant)** |
| **50% dropout advantage over native-NaN XGBoost** | **+32.15 ± 1.43 µg/m³** (62.76 vs. 94.91 µg/m³) |
| **Clean split-conformal empirical coverage (95% nominal)** | **93.4%** (width 145.2 µg/m³, $q_{0.95} = 79.86$ µg/m³) |
| **50% dropout split-conformal empirical coverage** | **89.5%** (width 153.4 µg/m³) |
| **Multi-horizon $t+3$ / $t+7$ RMSE (XGBoost vs. Smog Net vs. Pers.)** | **55.17 / 57.44** vs. 58.75 / 64.09 vs. 61.74 / 72.94 µg/m³ |
| **FIRMS ablation RMSE (Calendar / FIRMS-only / Combined)** | **40.47 / 40.73 / 40.31 µg/m³** ($-0.16$ µg/m³ combined gain) |
| **Six-city zero-shot frozen Delhi XGBoost $R^2$ (real NASA POWER)** | Positive in all 6 cities (**0.187 to 0.826**); beats persistence in Gurugram, Lucknow, Chennai |

> **Key Scientific Takeaway:** Enforcing strict chronological stacking caused the four neural base learners to receive zero meta-weight on the primary fixed holdout (and minimal weight across walk-forward folds), collapsing the ensemble into a tree-dominated blend (Random Forest 0.684, Gradient Boosting 0.317, XGBoost 0.099). The +3.49 µg/m³ advantage over median-imputed XGBoost at 50% dropout was **not statistically significant** after Holm–Bonferroni correction ($p_{\text{Holm}} = 0.144$). Explicit training-median imputation (rather than native tree NaN routing) delivered the largest resilience gain (+32.15 µg/m³ at 50% dropout), while standalone tuned XGBoost led at multi-day horizons ($t+3$ and $t+7$).

---

## Architecture

Smog Net stacks **seven** base learners trained on $\log(1 + \text{PM}_{2.5})$ targets with $\max(1.0, \exp(\hat{z}) - 1)$ inversion:

1. **Tuned XGBoost** (Optuna HPO: 239 trees, max depth 4, lr 0.067) — 37 tabular features
2. **Random Forest** (150 trees, max depth 12) — 37 tabular features
3. **Gradient Boosting** (150 trees, max depth 5, lr 0.05) — 37 tabular features
4. **Tabular MLP** (128–64–32 units, LayerNorm, dropout 0.2) — standardized 37 tabular features
5. **Sequence LSTM** (2-layer unidirectional, hidden size 48) — 14-day $\times$ 18-channel tensor
6. **BiLSTM + Temporal Attention** (Optuna HPO: 2-layer, hidden size 96) — 14-day $\times$ 18-channel tensor
7. **1D-CNN–BiLSTM + Temporal Attention** (Conv1d$\times$2 [64 ch] + BiLSTM [96]) — 14-day $\times$ 18-channel tensor

Predictions are combined by a **non-negative Ridge meta-learner** ($\alpha = 10.0$) fitted to strictly chronological `TimeSeriesSplit` OOF predictions with a 14-day embargo. Because deep sequence learners underfit relative to trees on short expanding OOF prefixes, all four neural branches received `0.0` weight on the primary fixed holdout; neural components are therefore not presented as demonstrating superior predictive accuracy.

---

## Repository Structure

```text
Smognet/
├── README.md                              # Phase 2 research overview and reproduction guide
├── LICENSE                                # MIT License
├── requirements.txt                       # Pinned Python 3.10.11 dependencies
├── best_params.json                       # Optuna-tuned XGBoost & BiLSTM hyperparameters
├── data_loader.py / features.py / models.py / evaluate.py  # Core library modules
├── reproducibility/
│   ├── run_causal_phase2_pipeline.py      # Master strictly causal Phase 2 execution script
│   ├── generate_figure1_7learner.py       # 300 DPI 7-learner architecture diagram generator
│   └── phase2_causal_results.json         # Complete verified Phase 2 numerical outputs
├── results/
│   └── FINAL_RESULTS_LEDGER.csv           # 30-entry canonical results ledger
├── figures/
│   ├── FIGURE_1_architecture_diagram.png
│   ├── FIGURE_2_test_window_forecast_vs_actual.png
│   ├── FIGURE_3_sensor_dropout_degradation.png
│   ├── FIGURE_4_multi_horizon_forecasting.png
│   └── FIGURE_5_shap_summary_firms_counterfactual.png
├── data/
│   ├── README.md                          # Detailed data provenance & licensing
│   ├── city_day.csv                       # City-level daily CPCB aggregates (Kaggle CC0 1.0)
│   ├── nasa_power_delhi.csv               # NASA POWER MERRA-2 daily reanalysis (Delhi)
│   ├── nasa_power_cities/                 # NASA POWER MERRA-2 daily reanalysis (6 cities)
│   └── firms_punjab_haryana_daily_2015_2020.csv  # Aggregated MODIS active-fire counts & FRP
├── paper/
│   ├── main_final.tex                     # Final Scientific Reports LaTeX manuscript
│   ├── main_final.bib                     # Verified bibliography
│   └── main_final.pdf                     # Compiled 20-page manuscript PDF
└── docs/
    ├── DATA_PROVENANCE_AND_LICENSING.md   # Dataset origins, retrieval dates, and licenses
    └── SCIENTIFIC_AUDIT.md                # Phase 1 vs. Phase 2 blocker resolution audit
```

---

## Installation & Reproduction

### 1. Environment Setup (Tested on Python 3.10.11, NVIDIA CUDA 11.8)

```bash
git clone https://github.com/hx010207/Smognet.git
cd Smognet
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Reproducing All Phase 2 Experiments and Figures

All permitted datasets (`data/city_day.csv`, `data/nasa_power_delhi.csv`, `data/nasa_power_cities/*.csv`, and `data/firms_punjab_haryana_daily_2015_2020.csv`) are included in `data/`. Run the complete strictly causal Phase 2 suite (preprocessing, 5-fold walk-forward CV, chronological stacking, 50-mask sensor dropout, 5 structured outages, HAC Diebold–Mariano + Holm–Bonferroni tests, split conformal coverage, 7-learner multi-horizon $t+1/t+3/t+7$, causal FIRMS ablation + TreeSHAP, 6-city real-meteorology transfer, and regeneration of Figures 2–5):

```bash
python reproducibility/run_causal_phase2_pipeline.py
python reproducibility/generate_figure1_7learner.py
```

*(Optional)* To re-download raw NASA FIRMS MODIS detections from the NASA FIRMS Area API, obtain a free key at `https://firms.modaps.eosdis.nasa.gov/api/map_key/`, set `FIRMS_MAP_KEY` as an environment variable (never commit keys), and run `python fetch_firms_data.py`.

---

## Data Provenance & Licences

See [`docs/DATA_PROVENANCE_AND_LICENSING.md`](docs/DATA_PROVENANCE_AND_LICENSING.md) for full details:

- **City-level daily air-quality data (`data/city_day.csv`):** Compiled from Central Pollution Control Board (CPCB), Government of India air-quality monitoring records; originally curated and distributed on Kaggle as *Air Quality Data in India (2015–2020)* by Rohan Rao (`https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india`) under **CC0 1.0 Public Domain**, mirrored at `https://github.com/adityarc19/aqi-india`. Note that `city_day.csv` contains city-level daily aggregates rather than raw individual station telemetry.
- **Meteorological reanalysis (`data/nasa_power_delhi.csv`, `data/nasa_power_cities/*.csv`):** NASA Prediction of Worldwide Energy Resources (POWER) API (`https://power.larc.nasa.gov/api/temporal/daily/point`, Renewable Energy community, Source Native Resolution Daily Data backed by MERRA-2 `0.5° × 0.625°` reanalysis). Retrieved 2026-09-17 (Delhi) and 2026-11-27 (six transfer cities). Openly redistributable NASA public data with attribution.
- **Satellite active-fire detections (`data/firms_punjab_haryana_daily_2015_2020.csv`):** Daily aggregated MODIS Standard Processing (`MODIS_SP`, Terra & Aqua) fire counts and Fire Radiative Power (FRP, MW) retrieved via NASA FIRMS / LANCE ESDIS (`https://firms.modaps.eosdis.nasa.gov/`). Open NASA data with attribution.
- **Software code:** MIT License (see [`LICENSE`](LICENSE)).

---

## Citation

> Harshit S Jain, Aayushi R, and Ambili K N (2026). *Smog Net: Strictly Causal Evaluation of a Multimodal Ensemble for PM2.5 Forecasting Under Telemetry Degradation in Delhi-NCR.* Manuscript prepared for *Scientific Reports*. Code repository: `https://github.com/hx010207/Smognet`.

*A permanent archival DOI will be added here once a Zenodo deposit linked to the published release is minted.*
