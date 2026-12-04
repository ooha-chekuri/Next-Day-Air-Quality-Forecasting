# Milestone 1: Data audit report

Environment: Python 3.12.3, pandas 3.0.6, numpy 2.5.4

## 1. Raw file

- File: `/home/claude/aqi-project/data/raw/city_day.csv`
- SHA-256: `0d84b21c3e4878bbad8df362f2ab05f61ad959538dddf5918e714077ed3c1847` (unchanged)

## 2. Checks against the report

**16 passed, 0 failed.**

| check | report_says | found_in_file | status |
|---|---|---|---|
| Row count | 29531 | 29531 | PASS |
| Column count | 16 | 16 | PASS |
| Column names match report | ['City', 'Date', 'PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', | ['City', 'Date', 'PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', | PASS |
| Number of cities | 26 | 26 | PASS |
| First date | 2015-01-01 | 2015-01-01 | PASS |
| Last date | 2020-07-01 | 2020-07-01 | PASS |
| Duplicate (City, Date) rows | 0 | 0 | PASS |
| Missing calendar dates inside city histories | 0 | 0 | PASS |
| Rows with missing AQI | 4681 | 4681 | PASS |
| Rows with missing AQI_Bucket | 4681 | 4681 | PASS |
| Rows where only one of AQI / AQI_Bucket is missing | 0 | 0 | PASS |
| Labelled rows (AQI_Bucket present) | 24850 | 24850 | PASS |
| Xylene missing (%) | 61.32 | 61.32 | PASS |
| Categories present equal the six expected | ['Good', 'Moderate', 'Poor', 'Satisfactory', 'Severe', 'Very | ['Good', 'Moderate', 'Poor', 'Satisfactory', 'Severe', 'Very | PASS |
| City-selection rule gives 17 cities | 17 | 17 | PASS |
| Selected cities equal the report's list | ['Ahmedabad', 'Amaravati', 'Amritsar', 'Bengaluru', 'Brajraj | ['Ahmedabad', 'Amaravati', 'Amritsar', 'Bengaluru', 'Brajraj | PASS |

## 3. Missing values by column

| column | missing | missing_pct |
|---|---|---|
| City | 0 | 0.0 |
| Date | 0 | 0.0 |
| PM2.5 | 4598 | 15.57 |
| PM10 | 11140 | 37.72 |
| NO | 3582 | 12.13 |
| NO2 | 3585 | 12.14 |
| NOx | 4185 | 14.17 |
| NH3 | 10328 | 34.97 |
| CO | 2059 | 6.97 |
| SO2 | 3854 | 13.05 |
| O3 | 4022 | 13.62 |
| Benzene | 5623 | 19.04 |
| Toluene | 8041 | 27.23 |
| Xylene | 18109 | 61.32 |
| AQI | 4681 | 15.85 |
| AQI_Bucket | 4681 | 15.85 |

## 4. AQI category distribution (labelled rows)

| category | rows | share_pct |
|---|---|---|
| Good | 1341 | 5.4 |
| Satisfactory | 8224 | 33.1 |
| Moderate | 8829 | 35.5 |
| Poor | 2781 | 11.2 |
| Very Poor | 2337 | 9.4 |
| Severe | 1338 | 5.4 |

## 5. Cities

`selected` = first record before 2018-01-01.

| City | first_date | last_date | days | AQI_missing_pct | PM2.5_missing_pct | labelled_days | selected |
|---|---|---|---|---|---|---|---|
| Ahmedabad | 2015-01-01 | 2020-07-01 | 2009 | 33.6 | 31.3 | 1334 | True |
| Bengaluru | 2015-01-01 | 2020-07-01 | 2009 | 4.9 | 7.3 | 1910 | True |
| Chennai | 2015-01-01 | 2020-07-01 | 2009 | 6.2 | 5.8 | 1884 | True |
| Delhi | 2015-01-01 | 2020-07-01 | 2009 | 0.5 | 0.1 | 1999 | True |
| Lucknow | 2015-01-01 | 2020-07-01 | 2009 | 5.8 | 5.1 | 1893 | True |
| Mumbai | 2015-01-01 | 2020-07-01 | 2009 | 61.4 | 61.0 | 775 | True |
| Hyderabad | 2015-01-04 | 2020-07-01 | 2006 | 6.3 | 5.7 | 1880 | True |
| Patna | 2015-06-01 | 2020-07-01 | 1858 | 21.5 | 17.3 | 1459 | True |
| Gurugram | 2015-11-27 | 2020-07-01 | 1679 | 13.5 | 9.2 | 1453 | True |
| Visakhapatnam | 2016-07-01 | 2020-07-01 | 1462 | 19.9 | 15.7 | 1171 | True |
| Amritsar | 2017-02-27 | 2020-07-01 | 1221 | 7.8 | 10.5 | 1126 | True |
| Jorapokhar | 2017-04-20 | 2020-07-01 | 1169 | 34.0 | 67.6 | 771 | True |
| Jaipur | 2017-06-14 | 2020-07-01 | 1114 | 1.8 | 1.1 | 1094 | True |
| Thiruvananthapuram | 2017-06-16 | 2020-07-01 | 1112 | 5.4 | 3.8 | 1052 | True |
| Amaravati | 2017-11-24 | 2020-07-01 | 951 | 11.6 | 6.2 | 841 | True |
| Brajrajnagar | 2017-12-07 | 2020-07-01 | 938 | 24.0 | 19.7 | 713 | True |
| Talcher | 2017-12-20 | 2020-07-01 | 925 | 24.5 | 19.9 | 698 | True |
| Kolkata | 2018-04-10 | 2020-07-01 | 814 | 7.4 | 6.8 | 754 | False |
| Guwahati | 2019-02-16 | 2020-07-01 | 502 | 1.4 | 0.2 | 495 | False |
| Coimbatore | 2019-06-12 | 2020-07-01 | 386 | 10.9 | 2.1 | 344 | False |
| Shillong | 2019-08-27 | 2020-07-01 | 310 | 33.9 | 20.6 | 205 | False |
| Chandigarh | 2019-09-02 | 2020-07-01 | 304 | 1.6 | 4.9 | 299 | False |
| Bhopal | 2019-09-17 | 2020-07-01 | 289 | 3.8 | 3.1 | 278 | False |
| Ernakulam | 2020-01-22 | 2020-07-01 | 162 | 5.6 | 2.5 | 153 | False |
| Kochi | 2020-01-22 | 2020-07-01 | 162 | 2.5 | 0.0 | 158 | False |
| Aizawl | 2020-03-11 | 2020-07-01 | 113 | 1.8 | 1.8 | 111 | False |

Selected cities (17): Ahmedabad, Amaravati, Amritsar, Bengaluru, Brajrajnagar, Chennai, Delhi, Gurugram, Hyderabad, Jaipur, Jorapokhar, Lucknow, Mumbai, Patna, Talcher, Thiruvananthapuram, Visakhapatnam

## 6. Usable examples per split (raw-label preview)

An example is usable when today's and tomorrow's categories are both known and the next row is the next calendar day. This preview needs no cleaning, so it can be compared directly with the report.

| split | usable_rows_by_target_date | usable_rows_by_origin_date | report_planning_trial |
|---|---|---|---|
| train | 12820 | 12836 | 12836 |
| validation | 5836 | 5837 | 5837 |
| test | 2941 | 2924 | 2924 |

Class mix of tomorrow's category per split (%, split by target date):

| split | Good | Satisfactory | Moderate | Poor | Very Poor | Severe |
|---|---|---|---|---|---|---|
| train | 2.8 | 27.4 | 36.8 | 13.1 | 12.7 | 7.2 |
| validation | 4.0 | 35.2 | 37.4 | 10.3 | 7.4 | 5.6 |
| test | 6.7 | 44.0 | 37.7 | 7.1 | 3.3 | 1.2 |

## 7. Unexpected findings and notes

| issue | detail | action |
|---|---|---|
| AQI values above 500 (CPCB scale stops at 500) | 543 rows, max 2049; labels: {'Severe': 543}; top cities: {'Ahmedabad': 412, 'Delhi': 48, 'Patna': 25} | Keep (decision in report: they stay Severe). |
| AQI_Bucket versus AQI ranges | 0 rows where the label disagrees with the CPCB range for that AQI | None needed. |
| Negative pollutant or AQI values | 0 values | None needed. |
| Very large PM2.5 readings (> 900) | 5 rows, max 950 | Keep (real extreme days or sensor errors cannot be told apart). |
| Very large PM10 readings (> 900) | 4 rows, max 1000 | Keep (real extreme days or sensor errors cannot be told apart). |
| Cities with fewer than 1,000 days | 12 of 26: ['Amaravati', 'Brajrajnagar', 'Talcher', 'Kolkata', 'Guwahati', 'Coimbatore', 'Shillong', 'Chandigarh', 'Bhopal', 'Ernakulam', 'Kochi', 'Aizawl'] | Excluded or limited by the 17-city rule where they start after 2017. |
| Selected cities with 30%+ of AQI missing | [['Ahmedabad', 33.6], ['Mumbai', 61.4], ['Jorapokhar', 34.0]] | Kept by the rule; they simply contribute fewer labelled examples. |
| City names with stray whitespace | 0 rows | None needed. |
| Split row counts differ slightly from report section 5.5 | The report's counts came from the planning trial, which split by ORIGIN date (and those numbers are reproduced exactly by the origin-date column). The specification splits by TARGET date. Difference vs report: {'train': -16, 'validation': -1, 'test': 17}. | Expected: boundary days move between splits. Needs your OK. |

## 8. Figures

- `results/figures/audit_missing_by_column.png`
- `results/figures/audit_class_distribution.png`
- `results/figures/audit_city_history.png`
- `results/figures/audit_cities_per_year.png`
- `results/figures/audit_missing_heatmap_city_column.png`
- `results/figures/audit_aqi_timeseries_sample.png`
- `results/figures/audit_aqi_above_500_by_city.png`
- `results/figures/audit_class_mix_by_split.png`
