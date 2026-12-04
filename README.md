# Next-Day Air Quality Forecasting for Indian Cities

Predict tomorrow's AQI category (Good, Satisfactory, Moderate, Poor, Very Poor,
Severe) for 17 Indian cities from daily CPCB data (Kaggle: *Air Quality Data in
India 2015-2020*). Models: persistence baseline, Random Forest, XGBoost and a
Temporal Convolutional Network (TCN). The report PDF is referenced by the
project history but is not present in this repository; finalized implementation
decisions are recorded in `configs/config.py` and the milestone documentation.

## Status

| Milestone | Status |
|---|---|
| 1. Setup and dataset audit | **Done** (this README) |
| 2. Preprocessing and features | **Implemented** |
| 3. Baseline, Random Forest, XGBoost | **Implemented** |
| 4. TCN | **Implemented** |
| 5A. City-wise, period-wise, and category-wise error analysis | **Implemented and verified** |
| 5B. Feature importance and explainability | **Implemented** |
| 6. Streamlit research app | **Implemented** |

## Setup

From the project root in PowerShell on Windows (Python 3.12 recommended):

```bash
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For bash on macOS/Linux, activate with `source .venv/bin/activate`. Keep the
original Kaggle `city_day.csv` at `data/raw/city_day.csv` for preprocessing and
historical application inference. The app and saved-artifact analyses do not
retrain models.

Final verification and launch commands (also run from the project root):

```bash
python -m pytest -q --basetemp=.pytest_tmp
streamlit run app/streamlit_app.py
```

## Run Milestone 1

Run everything **from the project root** (the folder that contains `src/`).

1. Put the Kaggle ZIP in `data/raw/` (any file name ending in `.zip`), or keep it
   anywhere and pass its path:

```bash
python src/data_audit.py                       # ZIP or CSV already in data/raw/
python src/data_audit.py --zip "C:/path/to/Air_Quality_Data_in_India__2015_-_2020_.zip"
python -m pytest -q --basetemp=.pytest_tmp     # full suite (46 tests currently)
```

What happens: only `city_day.csv` is copied out of the ZIP into `data/raw/`
(byte for byte, never edited), its SHA-256 checksum is stored in
`data/raw/city_day.csv.sha256`, and the audit compares the file with the facts
in the report.

## Run Milestone 2

From the project root, run:

```bash
python src/preprocessing.py
python -m pytest -q --basetemp=.pytest_tmp
```

Milestone 2 loads the original file through `src/data_loader.py`, keeps the 17
configured cities, drops Xylene, and creates the next-day `AQI_Bucket` target
within each city. It keeps only consecutive-day pairs with both labels present
and assigns partitions from the target date. Features include current pollutant
and AQI values, 1/3/7-day lags, trailing 3/7/14-day PM2.5 and AQI means, calendar
features, city indicators, and original-missingness indicators for PM10 and NH3.
Missing features are forward-filled within city for up to three calendar days;
remaining gaps and unavailable early-history lag values use per-city then
overall medians fitted from the full raw feature history on training-origin
dates only (including days without usable AQI labels). No target labels are
imputed and no backward fill is used.

Outputs are written to `data/clean/` (`train.csv`, `validation.csv`, `test.csv`,
`preprocessing_artifacts.json`, and `feature_schema.json`), with row counts and
the feature listing in `results/metrics/preprocessing_summary.md` and
`preprocessing_summary.json`, plus a training target distribution chart in
`results/figures/`. Processed CSVs and artifacts are regenerable and ignored by
Git.

## Run Milestone 3

After Milestone 2 outputs exist, run from the project root:

```bash
python src/train_models.py
python -m pytest -q --basetemp=.pytest_tmp
```

The script validates the persisted 76-feature schema, fits the persistence
baseline, Random Forest, and XGBoost using only training rows, and writes a
validation assessment before reading the processed test partition. XGBoost uses
balanced sample weights computed from training labels. The six-category order
is fixed in `configs/config.py`. Test metrics are calculated after the supplied
model configurations have been fitted and validation results assessed.

Models are saved under `results/models/`; predictions are saved under
`results/predictions/`; aggregate and per-category metrics are saved under
`results/metrics/`; and confusion matrix figures are saved under
`results/figures/`.

## Run Milestone 4

With Milestone 2 outputs and Milestone 3 artifacts present, run:

```bash
python src/train_tcn.py
python -m pytest -q --basetemp=.pytest_tmp
```

The TCN runs separate 30-day and 60-day experiments. It builds windows from
Milestone 2's label-free daily feature history, including unlabeled historical
days, and requires every raw city/date to exist for all timesteps in a window.
Each window ends on its origin date; only Milestone 2's valid next-day labels
provide targets and target-date partitions. Validation context can include
training history; test context can include earlier history. No window crosses
a city or missing calendar date.

The scaler is fit on real training-origin feature observations through
2018-12-30. Continuous features are standardized; binary city and missingness
flags are passed through unchanged. The TCN uses four residual blocks, two
causal dilated convolutions per block (dilations 1, 2, 4, 8), 16 channels,
kernel size 3, ReLU and 0.2 dropout, then classifies from the final timestep.
Each sequence length runs three configurable seeds, up to 50 epochs, with
Adam, training-only class weights, and patience-7 early stopping on validation
macro-F1. The checkpoint and seed for each length are selected by validation
macro-F1 before the test split is built or scored.

TCN checkpoints and scaler are saved under `results/models/`; epoch histories,
sequence counts, metrics, comparisons, and predictions are saved under
`results/tcn_history/`, `results/metrics/`, and `results/predictions/`;
confusion matrices are saved under `results/figures/`. The combined comparison
table is `results/metrics/model_comparison_milestone4.csv`.

## Run Milestone 5A error analysis

With the saved Milestone 3 and 4 prediction CSVs present, run:

```bash
python src/error_analysis.py
python -m pytest -q --basetemp=.pytest_tmp
```

This analysis reads prediction CSVs only and does not load or retrain models.
It normalizes the tabular and TCN file schemas, reports coverage for each
split, and evaluates the test predictions on common city/target-date rows.
The March 1–24, 2020 transition period is reported separately. New tables and
the analysis summary are written to `results/analysis/`; new visualizations
use distinct filenames under `results/figures/` so prior milestone artifacts
are preserved. City-level metrics include sample counts to show when a score
is based on few examples.

## Run Milestone 5B explainability

This uses the existing saved XGBoost model and validation feature rows; it does
not train a model or use test features for explanation or selection.

```bash
python src/explainability.py
```

Native XGBoost gain is always produced. If SHAP is installed and its TreeExplainer
works with the saved model, the script also produces a class-specific SHAP summary
from a deterministic sample of validation rows. Native gain is a model split
importance, not causal evidence or an individual prediction explanation. Files
are saved under `results/explainability/`.

## Run the Streamlit application

```bash
streamlit run app/streamlit_app.py
```

The app loads saved estimators, checkpoints, the training-fitted imputer and
TCN scaler. It never trains on startup. Selected-date features are built from
city history through the origin date. The TCN requires a complete observed
30- or 60-day city window; otherwise that model is reported unavailable for
the selected date. AQI actuals are shown only when present in the raw history.
The app is historical only and does not make live forecasts.

## Reproduction, model settings, and data provenance

Run commands from the repository root with its `.venv` activated. To rebuild
all artifacts from the raw input, use this order:

```bash
python src/data_audit.py
python src/preprocessing.py
python src/train_models.py
python src/train_tcn.py
python src/error_analysis.py
python src/explainability.py
python src/reproducibility.py
python -m pytest -q --basetemp=.pytest_tmp
```

Training the models is only necessary to regenerate checkpoints; the app and
explainability scripts use saved artifacts. The train/validation/test split is
based on target date (through 2018-12-31; calendar 2019; 2020-01-01 through
2020-07-01). The fixed categories are Good, Satisfactory, Moderate, Poor,
Very Poor, Severe. Random Forest uses 300 trees, minimum leaf size 3, seed 42,
and balanced classes. XGBoost uses 300 trees, depth 5, learning rate 0.05,
subsample and column sample 0.8, seed 42, and training-only balanced sample
weights. TCN uses 30- and 60-day sequences, four 16-channel residual blocks,
kernel size 3, dropout 0.2, learning rate 0.001, up to 50 epochs, patience 7,
batch size 256, and seeds 42, 43, 44; the saved selected checkpoints use seed
44 (chosen using validation macro-F1). Full stored settings are under
`results/models/` and `results/reproducibility/environment_versions.json`.

The dataset source identified by the existing project materials is Kaggle,
*Air Quality Data in India (2015–2020)*, `city_day.csv`. The original CSV is
preserved in `data/raw/`. The project archive does not contain the referenced
specification PDF or a copy of the dataset's license text. The local citation
is therefore incomplete: it has the platform, dataset title and filename, but
not the uploader, dataset URL/version, or license. The environment record
captures the source name and raw-file SHA-256; complete the citation from the
Kaggle dataset page and verify its attribution and license terms before
redistributing the data.

Known limitations: observations end on 2020-07-01; no weather, traffic, or
forecast meteorology inputs are available; city AQI categories are imbalanced;
results describe this fixed historical sample and should not be interpreted as
live predictions or causal effects of lockdown. `results/final_research_summary.md`
collects the measured project results and limitations.

## Outputs

| File | What it is |
|---|---|
| `results/metrics/audit_report.md` | The audit report: checks, tables, findings |
| `results/metrics/audit_summary.json` | Same results, machine-readable |
| `results/metrics/audit_*.csv` | One CSV per table in the report |
| `results/figures/audit_*.png` | Eight charts |

## Files

| File | Purpose |
|---|---|
| `configs/config.py` | Paths, seed, city rule, split dates, expected dataset facts |
| `src/data_loader.py` | Find, extract and read `city_day.csv`; checksum; clear errors |
| `src/data_audit.py` | The audit (checks, tables, figures, report) |
| `src/preprocessing.py` | Target construction, training-only imputation, temporal features, and Milestone 2 outputs |
| `src/baseline.py` | Current-category alignment for the persistence baseline |
| `src/evaluate.py` | Fixed-order metrics and confusion matrix outputs |
| `src/train_models.py` | Train and evaluate Milestone 3 methods |
| `src/tcn_model.py` | Causal convolution and residual TCN architecture |
| `src/tcn_data.py` | Training-only scaling and city/calendar-safe sequence construction |
| `src/train_tcn.py` | Train, select, and evaluate the 30-day and 60-day TCN experiments |
| `src/error_analysis.py` | Analyze saved predictions by category, city, and 2020 period; no training |
| `src/explainability.py` | Saved XGBoost gain and optional validation-only SHAP analysis |
| `src/inference.py` | Load artifacts and create past-only tabular/TCN predictions |
| `app/streamlit_app.py` | Historical prediction and evaluation dashboard |
| `src/reproducibility.py` | Record local library versions and saved experiment configuration |
| `tests/test_data_audit.py` | Tests for the city rule, date gaps, target-date split, loader |
| `tests/test_preprocessing.py` | Tests for Milestone 2 target, temporal features, imputation, splits, and leakage |
| `tests/test_models.py` | Tests for baseline alignment, schema guards, metrics, and train-only fitting |
| `tests/test_tcn.py` | Tests for temporal sequences, causality, scaling, class weights, and reproducibility |
| `tests/test_error_analysis.py` | Tests for city/date comparison helpers, metrics, and period boundaries |
| `tests/test_inference.py` | Tests for inference feature alignment, probabilities, dates, and sequence windows |
| `tests/test_explainability.py` | Tests for XGBoost gain extraction and feature grouping |
| `requirements.txt` | Libraries for the whole project |

`app/` contains the Streamlit application; `notebooks/` remains available for
additional exploratory work.

## Rules this project follows

- Raw data is never edited.
- Past-only features, training-only statistics, split by calendar date on the
  **target** day, no resampling before the split.
- Final results are generated by the code, never typed in.
