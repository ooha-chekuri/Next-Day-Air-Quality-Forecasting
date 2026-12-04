"""Milestone 2 target, temporal features, splits, and leakage protections."""
import numpy as np
import pandas as pd

from configs import config
from src import preprocessing as prep


def daily_rows(city, start, count, *, base=10.0, label="Good"):
    dates = pd.date_range(start, periods=count, freq="D")
    frame = pd.DataFrame({"City": city, "Date": dates})
    for col in prep.POLLUTANTS:
        frame[col] = base
    frame["AQI"] = base
    frame["AQI_Bucket"] = label
    frame["Xylene"] = 123.0
    return frame


def test_next_day_target_and_target_date_split_boundary():
    frame = daily_rows("Delhi", "2018-12-30", 4, label="Moderate")
    frame.loc[frame.Date.eq(pd.Timestamp("2018-12-31")), "AQI_Bucket"] = "Poor"
    frame.loc[frame.Date.eq(pd.Timestamp("2019-01-01")), "AQI_Bucket"] = "Severe"
    examples = prep.make_examples(frame)
    row = examples.loc[examples.Date.eq(pd.Timestamp("2018-12-31"))].iloc[0]
    assert row.target == "Severe"
    assert row.target_date == pd.Timestamp("2019-01-01")
    assert row.split == "validation"


def test_consecutive_days_missing_target_and_city_boundary_filtering():
    a = daily_rows("Delhi", "2019-01-01", 3)
    a.loc[a.Date.eq(pd.Timestamp("2019-01-02")), "AQI_Bucket"] = np.nan
    # Remove a calendar day: rows on either side cannot form a target pair.
    a = a.loc[~a.Date.eq(pd.Timestamp("2019-01-03"))]
    b = daily_rows("Mumbai", "2019-01-01", 3, label="Poor")
    frame = pd.concat([a, b], ignore_index=True)
    rows = prep.make_examples(frame)
    assert not rows.empty
    assert (rows.Date + pd.Timedelta(days=1) == rows.target_date).all()
    assert not rows.target.isna().any()
    assert set(rows.City).issubset({"Delhi", "Mumbai"})
    assert not ((rows.City == "Delhi") & (rows.target == "Poor")).any()


def test_lags_and_trailing_rolling_means_use_current_and_past_only():
    frame = daily_rows("Delhi", "2018-12-10", 20)
    frame["PM2.5"] = np.arange(20, dtype=float)
    frame["AQI"] = np.arange(100, 120, dtype=float)
    examples = prep.make_examples(frame)
    imputer = prep.fit_imputer(frame)
    panel = prep._make_daily_panel(frame, imputer).set_index("Date")
    day = pd.Timestamp("2018-12-24")
    assert panel.loc[day, "PM2.5_lag_1d"] == 13
    assert panel.loc[day, "PM2.5_lag_3d"] == 11
    assert panel.loc[day, "PM2.5_rolling_mean_3d"] == 13
    assert panel.loc[day, "PM2.5_rolling_mean_7d"] == 11
    changed_future = frame.copy()
    changed_future.loc[changed_future.Date.gt(day), "PM2.5"] = 99999
    panel_future = prep._make_daily_panel(changed_future, imputer).set_index("Date")
    assert panel_future.loc[day, "PM2.5_rolling_mean_14d"] == panel.loc[day, "PM2.5_rolling_mean_14d"]


def test_imputation_statistics_are_training_only_and_targets_are_never_filled():
    train = daily_rows("Delhi", "2018-12-27", 5)
    train.loc[train.Date.eq(pd.Timestamp("2018-12-29")), "PM10"] = np.nan
    validation = daily_rows("Delhi", "2019-12-29", 5, base=9000)
    validation.loc[validation.Date.eq(pd.Timestamp("2019-12-30")), "PM10"] = np.nan
    raw = pd.concat([train, validation], ignore_index=True)
    examples = prep.make_examples(raw)
    fitted = prep.fit_imputer(raw)
    assert fitted["overall_medians"]["PM10"] < 100
    assert fitted["fit_target_date_max"] == config.TRAIN_END
    splits, fitted_again = prep.build_processed_splits(raw)
    assert fitted_again["overall_medians"] == fitted["overall_medians"]
    assert splits["validation"]["PM10_was_missing"].eq(1).any()
    assert not splits["validation"]["target"].isna().any()


def test_unlabeled_feature_history_fills_and_fits_without_future_rows():
    raw = daily_rows("Delhi", "2018-12-26", 5)
    # This middle day has no category label, but its PM2.5 reading can carry
    # forward to the next date and belongs to training-origin history.
    raw.loc[raw.Date.eq(pd.Timestamp("2018-12-28")), "AQI_Bucket"] = np.nan
    raw.loc[raw.Date.eq(pd.Timestamp("2018-12-28")), "PM2.5"] = 100
    raw.loc[raw.Date.eq(pd.Timestamp("2018-12-29")), "PM2.5"] = np.nan
    raw.loc[raw.Date.eq(pd.Timestamp("2018-12-27")), "PM2.5"] = 20
    raw.loc[raw.Date.eq(pd.Timestamp("2018-12-30")), "PM2.5"] = 50
    validation = daily_rows("Delhi", "2019-01-01", 3, base=9000)
    test = daily_rows("Delhi", "2020-01-01", 3, base=80000)
    with_future = pd.concat([raw, validation, test], ignore_index=True)

    fitted = prep.fit_imputer(with_future)
    assert fitted["overall_medians"]["PM2.5"] == 50
    assert fitted["fit_origin_date_max"] == "2018-12-30"
    # If validation/test observations were included, this median would be much larger.
    fitted_without_future = prep.fit_imputer(raw)
    assert fitted["overall_medians"] == fitted_without_future["overall_medians"]

    panel = prep._make_daily_panel(with_future, fitted).set_index("Date")
    assert panel.loc[pd.Timestamp("2018-12-29"), "PM2.5"] == 100
    examples = prep.make_examples(with_future)
    assert examples["target"].notna().all()
    assert pd.isna(with_future.loc[with_future.Date.eq(pd.Timestamp("2018-12-28")), "AQI_Bucket"]).all()


def test_split_partition_is_determined_by_target_date():
    frame = daily_rows("Delhi", "2018-12-30", 4)
    splits, _ = prep.build_processed_splits(frame)
    val = splits["validation"]
    assert (val.target_date >= pd.Timestamp("2019-01-01")).all()
    assert (val.target_date <= pd.Timestamp("2019-12-31")).all()
    assert "AQI_Bucket" not in val.columns
    assert "target" not in prep.feature_columns()
