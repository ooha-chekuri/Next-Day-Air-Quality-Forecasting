# Final research results summary

## 1. Research objective and questions

The project evaluates next-day AQI category prediction for 17 selected Indian cities using the Kaggle *Air Quality Data in India (2015–2020)* `city_day.csv` history. It compares a persistence baseline, Random Forest, XGBoost, and TCN models using 30- and 60-day sequences.

The report PDF that may contain the original wording of the questions is not in the repository. The following are the project's operationalized RQ1–RQ4, answered from the saved test metrics and validation-only explainability outputs:

- **RQ1 — Can next-day AQI categories be forecast from historical city-level observations?** Yes, the saved models achieve test accuracy from 0.7086 to 0.7766 and macro-F1 from 0.6495 to 0.7115 across 2,941 held-out examples. XGBoost is the strongest overall in this split (0.7766 accuracy; 0.7115 macro-F1); these are historical holdout results, not a live forecast guarantee.
- **RQ2 — How do Persistence, Random Forest, XGBoost, and 30-/60-day TCN compare?** XGBoost leads test accuracy and macro-F1; Random Forest is second by macro-F1 (0.7050), followed by Persistence (0.6723), TCN 60-day (0.6572), and TCN 30-day (0.6495). All values are from the saved `model_comparison_milestone4.csv` results.
- **RQ3 — How does performance vary across cities, categories, and the 2020 periods?** XGBoost exceeds Persistence by city macro-F1 in 13 of 17 cities and is lower in four. Poor is XGBoost's lowest-recall category (0.625, support 208). The lockdown period's highest macro-F1 is Random Forest (0.4693; n=1,105); XGBoost is 0.4594 and Persistence 0.4345. Pre-lockdown, transition, and post-lockdown scores and the category distributions are detailed in Sections 5–6. These period differences are observational, not causal.
- **RQ4 — Which features contribute most to XGBoost predictions?** Native gain ranks current AQI first (19.1% of total gain), followed by 3-day AQI rolling mean (8.4%) and PM2.5 (4.9%). Grouped gain ranks lag features highest (26.3%), followed by AQI history (21.7%) and rolling averages (18.7%). Validation-only SHAP results for Moderate provide a complementary, non-causal explanation. See Section 7 and `results/explainability/`.

## 2. Dataset and preprocessing

The supplied raw file has 29,531 daily city records across 26 cities, from 2015-01-01 through 2020-07-01. Modeling retains the 17 configured cities and excludes Xylene. The next-day `AQI_Bucket` is shifted within city, and only consecutive calendar-day origin/target pairs with valid current and next-day labels are kept. Partitions are assigned by target date: training through 2018-12-31, validation in 2019, and test from 2020-01-01 through 2020-07-01.

The 76 feature columns include current pollutant/AQI measures, 1/3/7-day lags, trailing PM2.5/AQI averages for 3/7/14 days, calendar encodings, city indicators, and PM10/NH3 missingness flags. Imputation uses within-city forward fill limited to three days, then per-city and overall medians fitted on training-origin history only. No target labels are imputed; no backward fill is used. Processed row counts are 12,820 train, 5,836 validation, and 2,941 test.

## 3. Experimental setup

All models use the fixed category order Good, Satisfactory, Moderate, Poor, Very Poor, Severe. Random Forest uses 300 trees, minimum leaf size 3, balanced classes, and seed 42. XGBoost uses 300 trees, maximum depth 5, learning rate 0.05, row and column subsampling 0.8, seed 42, and training-only balanced sample weights. The TCN uses four 16-channel residual blocks, kernel 3, dropout 0.2, Adam learning rate 0.001, batch size 256, up to 50 epochs, patience 7, and seeds 42/43/44. Existing selected checkpoints use seed 44, selected by validation macro-F1. No model was retrained for the final application or explainability analysis.

## 4. Overall model comparison

Saved test predictions were evaluated on 2,941 common city/target-date rows per model.

| Model | Accuracy | Macro-F1 | Weighted F1 | Within-one-category accuracy |
|---|---:|---:|---:|---:|
| Persistence | 0.7667 | 0.6723 | 0.7671 | 0.9929 |
| Random Forest | 0.7667 | 0.7050 | 0.7693 | 0.9952 |
| XGBoost | 0.7766 | 0.7115 | 0.7788 | 0.9952 |
| TCN 30-day | 0.7086 | 0.6495 | 0.7146 | 0.9949 |
| TCN 60-day | 0.7310 | 0.6572 | 0.7358 | 0.9956 |

XGBoost has the highest saved test accuracy and macro-F1 in this experiment. The metrics describe this historical split and are not a guarantee of current forecasting performance.

## 5. City-wise and category-wise findings

On test macro-F1, XGBoost exceeds persistence in 13 cities and is lower in Ahmedabad, Amritsar, Chennai, and Thiruvananthapuram; there are no ties. Chennai is the weakest city across the listed model results: its lowest model macro-F1 is 0.204 for Random Forest (183 examples). City sample sizes vary from 108 to 183, so smaller city-level scores are less stable.

Poor and Very Poor are recurring low-recall categories. For XGBoost, Poor recall is 0.625 (208 examples) and Very Poor recall is 0.698 (96 examples). The largest XGBoost confusions include Moderate→Satisfactory (170 examples), Satisfactory→Moderate (133), and Moderate→Poor (89). Confusions between adjacent categories dominate many models, consistent with high within-one-category accuracy; this ordinal metric does not replace exact category accuracy.

## 6. Period-wise findings and lockdown comparison

The 2020 test period is divided into pre-lockdown (Jan 1–Feb 29), transition (Mar 1–24), lockdown (Mar 25–May 31), and post-lockdown (Jun 1–Jul 1). The transition interval is reported separately.

| Period | n | Persistence macro-F1 | XGBoost macro-F1 | Highest macro-F1 model |
|---|---:|---:|---:|---|
| Pre-lockdown | 990 | 0.6201 | 0.6639 | XGBoost (0.6639) |
| Transition | 367 | 0.6421 | 0.5839 | Persistence (0.6421) |
| Lockdown | 1,105 | 0.4345 | 0.4594 | Random Forest (0.4693) |
| Post-lockdown | 479 | 0.4169 | 0.4355 | XGBoost (0.4355) |

Persistence becomes relatively stronger compared with XGBoost during lockdown by macro-F1: the XGBoost-minus-persistence gap narrows from 0.044 pre-lockdown to 0.025 during lockdown. Random Forest, however, has the highest lockdown-period macro-F1. Category distribution also changes substantially: pre-lockdown has 30 Severe examples and lockdown has none; Poor falls from 164 to 18 and Very Poor from 91 to zero. The change is observational and cannot be attributed to lockdown; seasonality, changed category prevalence, and the short historical record are possible confounders.

## 7. Feature importance (Research Question 4)

Gain-based importance was extracted from the saved XGBoost model. Highest individual gain shares include current AQI (19.1%), 3-day AQI rolling mean (8.4%), PM2.5 (4.9%), 7-day AQI rolling mean (4.3%), and 14-day AQI rolling mean (2.3%). Grouped gain shares are AQI history 21.7%, lag features 26.3%, rolling averages 18.7%, pollutant measurements 14.9%, city features 14.0%, calendar features 2.5%, and missingness indicators 1.9%.

SHAP TreeExplainer also ran on a deterministic 250-row validation sample for the most frequent validation class, Moderate. This is an explanation of the fitted model on validation inputs, not a causal analysis. See `results/explainability/` for gain tables, charts, SHAP summary, status, and interpretation.

## 8. Limitations

- The source history ends on 2020-07-01. The application is not a live AQI service.
- Weather and meteorological forecasts are not included.
- City and category scores are based on unequal and sometimes small supports; severe categories are absent in some periods.
- Feature importance measures model reliance/split utility, not causation.
- Lockdown-period differences are observational and confounded by seasonality and changed category distribution.
- The project materials name the Kaggle dataset but do not include its license text or the referenced specification PDF. Check the current dataset page for license and attribution requirements before redistribution.

## 9. Conclusion and future work

Among the saved models, XGBoost has the strongest overall test macro-F1 and accuracy, while the persistence baseline remains competitive, particularly in the transition interval. TCNs achieve high within-one-category accuracy but lower exact-category macro-F1 than the tabular models on this test set. Future work could add weather features, improve minority-category recall, evaluate on newer independent data, quantify uncertainty, and validate the app with current operational data before any real-world use.

## Reproducibility files

- `results/metrics/model_comparison_milestone4.csv` — saved aggregate train/validation/test metrics.
- `results/analysis/` — city, category, period, and coverage analysis.
- `results/explainability/` — XGBoost gain and validation-only SHAP outputs.
- `results/reproducibility/environment_versions.json` — local environment versions, raw data SHA-256, and saved model configuration metadata.
