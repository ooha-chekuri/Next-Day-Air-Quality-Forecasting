# Milestone 5A error analysis

Primary analysis uses test predictions on common rows with nonmissing actual and predicted labels.
March 1–24, 2020 is reported separately as a transition period.

XGBoost exceeds persistence in 13 cities: Amaravati, Bengaluru, Brajrajnagar, Delhi, Gurugram, Hyderabad, Jaipur, Jorapokhar, Lucknow, Mumbai, Patna, Talcher, Visakhapatnam.
Ties: none.
Below persistence: Ahmedabad, Amritsar, Chennai, Thiruvananthapuram.

Weakest city/model combinations by macro-F1:
- Chennai — random_forest: macro-F1 0.204 (n=183)
- Chennai — tcn_30d: macro-F1 0.206 (n=183)
- Chennai — xgboost: macro-F1 0.212 (n=183)
- Chennai — tcn_60d: macro-F1 0.214 (n=183)
- Amritsar — tcn_30d: macro-F1 0.226 (n=171)
- Chennai — persistence: macro-F1 0.248 (n=183)
- Jaipur — persistence: macro-F1 0.269 (n=183)
- Thiruvananthapuram — random_forest: macro-F1 0.270 (n=183)

pre_lockdown: xgboost has highest macro-F1 (0.664); model scores: persistence=0.620, random_forest=0.650, tcn_30d=0.585, tcn_60d=0.576, xgboost=0.664.
transition: persistence has highest macro-F1 (0.642); model scores: persistence=0.642, random_forest=0.599, tcn_30d=0.505, tcn_60d=0.417, xgboost=0.584.
lockdown: random_forest has highest macro-F1 (0.469); model scores: persistence=0.434, random_forest=0.469, tcn_30d=0.382, tcn_60d=0.430, xgboost=0.459.
post_lockdown: xgboost has highest macro-F1 (0.436); model scores: persistence=0.417, random_forest=0.368, tcn_30d=0.319, tcn_60d=0.382, xgboost=0.436.

Persistence relative to XGBoost by macro-F1 gap (XGBoost minus persistence): pre-lockdown 0.044, lockdown 0.025.
This is an observational comparison; it does not establish that lockdown caused a change. Seasonality, category distribution changes, and the short historical record may confound differences.

Lowest recall and F1 by model:
- persistence: recall lowest for Poor, Very Poor; F1 lowest for Poor, Very Poor.
- random_forest: recall lowest for Very Poor, Poor; F1 lowest for Poor, Very Poor.
- tcn_30d: recall lowest for Severe, Poor; F1 lowest for Good, Poor.
- tcn_60d: recall lowest for Very Poor, Severe; F1 lowest for Poor, Very Poor.
- xgboost: recall lowest for Poor, Very Poor; F1 lowest for Poor, Very Poor.

Common test rows: 2,941.
City metrics with small sample sizes are less stable; inspect sample counts in city_wise_metrics.csv.
All metrics describe saved predictions. No model was retrained or selected using this analysis.
