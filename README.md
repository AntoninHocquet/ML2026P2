# ML-2026-P2: Clay Activation & R³ Pozzolanic Reactivity Database

This repository collects, harmonises and structures published experimental data on the pozzolanic reactivity of activated clays, measured by **R³ isothermal calorimetry** (Rapid, Relevant and Reliable; ASTM C1897-20 / RILEM TC 267-TRM). The goal is to predict R³ reactivity from the raw clay composition and the process settings, and to compare **calcination** with **mechanochemical activation (milling)** for a given clay.

---

## 📊 Data

Two ready-to-use tables, one per activation route. Each row is **one activated sample**: a raw clay treated under one set of process conditions, with its measured 7-day R³ heat. These CSVs are the source of truth: edit them directly.

| File | Rows | Distinct clays | Sources | Scope |
| :--- | :---: | :---: | :---: | :--- |
| [`data/calcination_dataset.csv`](data/calcination_dataset.csv) | 111 | 79 | 21 | Calcination with a dwell (static lab furnaces, one pilot rotary kiln), 400–1050 °C, air cooling. No flash calcination. |
| [`data/mechanical_dataset.csv`](data/mechanical_dataset.csv) | 142 | 28 | 17 | Laboratory planetary ball milling (Retsch PM100/PM400, Fritsch P6), clay milled alone. |
| [`data/datapoint_sources.csv`](data/datapoint_sources.csv) | 38 | — | 27 | List of sources: `dataset`, `reference` (author, year), `url` (DOI or link). Linked to the datasets by `reference`. |

### Where the data come from

The starting point is a spreadsheet supplied by our host laboratory, the **Laboratory of Construction Materials (LMC, EPFL)**: `TA_MCA_MTA_R3_XRF_QXRD_20261111.xlsx`. It is a compilation of **published** R³, XRF and QXRD measurements, so the original publications are cited as the source of each value.

| Origin of the R³ value | Calcination | Milling | Total |
| :--- | :---: | :---: | :---: |
| Supplied by LMC (spreadsheet) | 81 | 86 | 167 |
| Collected by the authors from the literature | 30 | 56 | 86 |
| **Total** | **111** | **142** | **253** |

Values collected by the authors:

- **Calcination (30 rows)**: Zunino & Scrivener 2024 (12), Koutsouradi 2024 (9), Panzer et al. 2024 (8), Marsh et al. 2023 (1).
- **Milling (56 rows)**: Marsh et al. 2026 (46 of its 48 rows), Mañosa et al. 2024, Applied Clay Science (5 of its 12 rows), Mañosa et al. 2024, Materials (5 rows: listed in the spreadsheet without an R³ value).

All the other rows come from the spreadsheet, with the same R³ values. Not used from the spreadsheet: rows without an R³ value, the mechano-thermal (MTA) sheet, the Bahhou 2026 secondary compilation (125 rows), 6 Martirena-Hernandez & Duverger 2026 rows (calcination temperature not reported) and 6 Callender 2026 rows (clay co-milled with glass or sodium silicate). The compilation that gathers the spreadsheet rows and our additions, with all the original columns, is [`data/raw/r3_unified_dataset.csv`](data/raw/r3_unified_dataset.csv) (268 rows, 15 of them not used in the final tables). The report's reference list states who supplied the values of each publication.

Every column of the raw compilation that is not used, and why (with numbers), is explained in [`notebooks/excluded_columns.ipynb`](notebooks/excluded_columns.ipynb). The notebook reads the raw compilation from [`data/raw/r3_unified_dataset.csv`](data/raw/r3_unified_dataset.csv).

### Columns

Missing counts are given as calcination / milling (out of 111 / 142 rows). "—" = column not in that file.

| Column | File(s) | Meaning (unit) | Role in a model | Missing | Missing-value handling |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `sample_id` | both | Unique sample identifier | Identifier, **not a feature** | 0 / 0 | — |
| `parent_clay_id` | both | Raw clay identifier (same publication + same raw composition). The same clay appears in several rows (several temperatures or milling settings) and can appear in both files | **Group key for cross-validation** (`GroupKFold`), not a feature | 0 / 0 | — |
| `reference` | both | Source publication (author, year); join key to `datapoint_sources.csv` | Filtering, leave-one-source-out validation; **not a feature** | 0 / 0 | — |
| `kaolinite_pct` | both | Kaolinite in the raw clay (wt%); the main reactive mineral once activated | Feature (composition) | 19 / 61 | 0 where the source mineralogy is complete (sum of all quantified phases ≥ 94 %) and for pure 2:1 reference minerals (illite, montmorillonite). Theoretical value (100) for the Plusquellec reference kaolinite. Otherwise left empty |
| `illite_mica_pct` | both | Illite + muscovite/mica (wt%); poorly reactive | Feature (composition) | 49 / 67 | 0 where the mineralogy is complete; otherwise left empty |
| `quartz_pct` | both | Quartz (wt%); inert, dilutes reactivity | Feature (composition) | 50 / 67 | 0 where the mineralogy is complete; otherwise left empty |
| `calcite_pct` | both | Calcite (wt%) | Feature (composition) | 55 / 91 | 0 where the mineralogy is complete; otherwise left empty |
| `sio2_pct` | both | SiO₂ of the raw clay, XRF (wt%) | Feature (composition) | 8 / 54 | Left empty (not measured ≠ 0) |
| `al2o3_pct` | both | Al₂O₃ (wt%); proxy for clay / kaolinite content | Feature (composition) | 8 / 54 | Left empty |
| `fe2o3_pct` | both | Fe₂O₃ (wt%); iron lowers reactivity | Feature (composition) | 9 / 59 | Left empty |
| `cao_pct` | both | CaO (wt%); mostly carbonates | Feature (composition) | 20 / 59 | Left empty |
| `mgo_pct` | both | MgO (wt%); smectite, dolomite | Feature (composition) | 20 / 61 | Left empty |
| `k2o_pct` | both | K₂O (wt%); proxy for illite / mica | Feature (composition) | 18 / 59 | Left empty |
| `na2o_pct` | both | Na₂O (wt%); alkalis (feldspar, smectite interlayer) | Feature (composition) | 30 / 93 | Left empty |
| `loi_pct` | both | Loss on ignition (wt%): structural water (kaolinite ≈ 14 %) + CO₂ of carbonates | Feature (composition) | 33 / 72 | Left empty |
| `calcination_temp_c` | calcination | Calcination temperature (°C) | Feature (process); the most important one. Non-monotonic effect (over-calcination above ~900 °C) | 0 / — | Rows without temperature are removed |
| `dwell_min` | calcination | Time at temperature (min) | Feature (process) | 10 / — | Left empty in the file. At model time: native NaN handling, or training-fold median (missingness indicators are off by default, see [Model features](#model-features-computed-in-scriptsdatapy)). Never 0 |
| `milling_time_min` | milling | Milling duration (min) | Feature (process) | — / 0 | — |
| `mill_rpm` | milling | Mill rotation speed (rpm); the most important milling feature | Feature (process) | — / 5 | Left empty |
| `ball_to_powder_ratio` | milling | Ball-to-powder mass ratio (–) | Feature (process) | — / 11 | Left empty |
| `grinding_aid_tea_wt_pct` | milling | Triethanolamine grinding aid (wt%) | **Not a feature**: only 15 / 142 rows are non-zero (3 clays; 11 rows are one dose series on a single clay), and adding it as a 0/1 flag does not lower the grouped-CV error (+2.9 J/g with ridge) | — / 0 | 0 when no grinding aid is reported (Plusquellec and Muzenda used TEA) |
| `r3_heat_7d_j_per_g` | both | **Target**: cumulative R³ heat at 7 days, 40 °C (J per g of activated clay), ASTM C1897 / RILEM / EN 17979 method A | **Target** | 0 / 0 | — |

### Missing values: rules

- **A 0 is written only when the absence is known**: a mineral not detected in a complete mineralogy, kaolinite in a pure 2:1 mineral, no grinding aid. Oxides and process settings are never set to 0.
- **Everything else is left empty** (= not measured). Recommended model: **ridge** with a square-root target (`scripts/models.py`), which has the lowest error for both routes (see [Results](#-results)). Ridge and random forest cannot handle missing values: impute with the **median of the training fold only**, inside the cross-validation. `HistGradientBoostingRegressor` handles missing values natively. Missingness indicators are off by default (see [Model features](#model-features-computed-in-scriptsdatapy)). Do not impute with statistics computed on the whole table (leakage), and do not use a global mean for minerals (missing values come from whole sources or clay types).
- **Known gap**: 48 milling rows (Marsh 2026 clays "K", "Mt" and "F") have no composition at all; it is not published (paper or Zenodo).

### Model features (computed in `scripts/data.py`)

These columns are **not in the CSVs**: `load_dataset()` computes the process terms, and `add_missing_indicators()` the indicators when they are requested, at load time, row by row (nothing is estimated from the data, so there is no leakage). Missing values stay NaN; median imputation is done inside each training fold by `make_imputer()`.

| Column | File | Definition | Why |
| :--- | :--- | :--- | :--- |
| `temp_c_centered_100` | calcination | (`calcination_temp_c` − 800) / 100 | Centring keeps T and T² weakly correlated |
| `temp_c_centered_100_sq` | calcination | square of the above | R³ rises with dehydroxylation then drops with over-calcination: a linear model needs a curvature term |
| `log_dwell_min` | calcination | ln(`dwell_min`) | Diminishing returns of longer dwell |
| `log_milling_time_min` | milling | ln(`milling_time_min`) | Milling energy ≈ rpm³ × BPR × time (Burgio et al. 1991); in logs each exponent becomes a coefficient |
| `log_mill_rpm` | milling | ln(`mill_rpm`) | idem |
| `log_bpr` | milling | ln(`ball_to_powder_ratio`) | idem |
| `missing_<cols>` | both | 1 if the value is missing, else 0; one column per distinct missingness pattern (e.g. `missing_illite_mica_pct+quartz_pct`) | **Off by default** (ablation only, see below). Identical patterns share one column to avoid exact collinearity |

Feature sets (`feature_list(kind, feature_set)`): `process` (process terms only), `process+mineralogy` (+ kaolinite, illite/mica, quartz, calcite), `all` (+ oxides and LOI). `build_features()` returns the columns of a feature set, with indicators only if `missing_indicators=True`.

**Why the missingness indicators are off.** With ridge and all features, adding them lowers the milling grouped-CV error (107.8 → 101.2 J/g, 95 % of seeds) but raises it on unseen sources (leave-one-source-out: 106.9 → 108.5 J/g), and raises the calcination error on every seed (121.9 → 129.7 J/g; 124.4 → 136.5 J/g on unseen sources). Which measurements are missing mostly identifies the source, not the clay, so the default features leave them out. Tree models are almost unaffected (HistGradientBoosting handles missing values natively). Reproduce with `python scripts/cv_repeated.py --missing-indicators` (writes `results/cv_repeated_*_with_indicators.csv`).

### How to validate

Always split by `parent_clay_id` (e.g. `GroupKFold`), so that the same clay never appears in both training and test. One split is too noisy to rank models, so repeat it over several seeds (`scripts/cv_repeated.py`). Baselines (grouped-CV RMSE of predicting the mean, 20 seeds): 225 J/g for calcination, 161 J/g for milling.

---

## 📈 Results

Grouped-CV RMSE in J/g, all features, mean ± std over 20 seeds (`results/cv_repeated_summary.csv`):

| Model | Calcination | Milling |
| :--- | :---: | :---: |
| Mean baseline | 224.9 ± 2.5 | 161.5 ± 2.1 |
| **Ridge** (square-root target, α = 10) | **121.9 ± 2.4** | **107.8 ± 9.2** |
| Random forest | 139.8 ± 5.8 | 116.0 ± 2.7 |
| Histogram gradient boosting | 139.9 ± 5.6 | 120.2 ± 4.9 |

Ridge is the best model on every seed for calcination, and on 16 of 20 seeds for milling.

---

## ▶️ How to reproduce

Python 3.12 or later, from the root of the repository:

```bash
pip install -r requirements.txt
python scripts/cv_repeated.py                        # main benchmark and feature ablation (about 10 min on 2 cores)
python scripts/cv_repeated.py --missing-indicators   # missingness-indicator ablation
python scripts/tune_models.py                        # nested tuning (much longer)
python scripts/alpha_sweep.py                        # sensitivity of ridge to alpha
python scripts/make_figs.py                          # figures of the report, written to figs/
```

| File | Content |
| :--- | :--- |
| `scripts/data.py` | Loads the datasets, computes the features |
| `scripts/models.py` | The four models compared |
| `scripts/cv_repeated.py` | Grouped, random and leave-one-source-out CV → `results/cv_repeated_*.csv` |
| `scripts/tune_models.py` | Nested grouped tuning and target transforms → `results/tuning_*.csv`. There, `Ridge (default)` is ridge **without** the square-root target; the final model corresponds to `Ridge (tuned, sqrt target)` with α fixed to 10 |
| `scripts/alpha_sweep.py` | Ridge RMSE for α in {1, 3, 10, 30, 100} → `results/alpha_sweep.csv` |
| `scripts/make_figs.py` | Report figures → `figs/`, and the descriptive numbers quoted in the text |
| `notebooks/r3_reactivity_modeling.ipynb` | Data exploration and out-of-fold predictions on one split |
| `notebooks/excluded_columns.ipynb` | Why some raw columns are not used |

---

## 🔬 Activation routes covered

1. **Calcination (thermal activation, TA)**: static laboratory furnaces and one pilot rotary kiln, 400–1050 °C, dwell 15–240 min, air cooling. Flash calcination and reducing-atmosphere cooling were excluded (not comparable).
2. **Milling (mechanochemical activation, MCA)**: laboratory planetary ball mills (Retsch PM100/PM400, Fritsch P6), 60–650 rpm, 5–720 min, ball-to-powder ratio 2–35, optional triethanolamine grinding aid.

*Removed from the repository*: combined mechano-thermal activation (MTA: 17 R³ values on about 6 clays, too few for a model) and the Bahhou 2026 secondary compilation (125 rows without per-row primary sources; adding it degraded the grouped cross-validation error from 161 to 188 J/g).
