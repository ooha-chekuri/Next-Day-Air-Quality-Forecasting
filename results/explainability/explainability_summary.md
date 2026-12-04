# XGBoost feature importance and explainability

Importance is extracted from the existing saved XGBoost model. No fitting or model selection is performed.
Native gain is a model split-utility measure; it is not causal evidence or a direction-of-effect estimate.

## Highest gain features
- `AQI` (19.1% of total gain)
- `AQI_rolling_mean_3d` (8.4% of total gain)
- `PM2.5` (4.9% of total gain)
- `AQI_rolling_mean_7d` (4.3% of total gain)
- `AQI_rolling_mean_14d` (2.3% of total gain)
- `city_Delhi` (2.0% of total gain)
- `city_Ahmedabad` (2.0% of total gain)
- `PM10` (2.0% of total gain)
- `city_Talcher` (1.9% of total gain)
- `CO` (1.8% of total gain)

## Gain by feature group
- Lag features: 26.3%
- AQI history: 21.7%
- Rolling averages: 18.7%
- Pollutant measurements: 14.9%
- City features: 14.0%
- Calendar features: 2.5%
- Missingness indicators: 1.9%

A SHAP summary for the Moderate class was computed from a deterministic sample of 250 validation rows.
The SHAP class shown is the most frequent validation target category; only validation features were used for SHAP.
The test split was not loaded for this analysis.
