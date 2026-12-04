"""Temporal, causal, reproducibility, and leakage tests for the TCN."""
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest
import torch

from configs import config
from src import preprocessing
from src.tcn_data import (apply_scaler, build_sequence_splits,
                          fit_training_scaler, make_daily_history)
from src.train_tcn import train_one_seed, training_class_weights
from src.tcn_data import SequenceSplit
from src.tcn_model import AQITCN, CausalConv1d


def raw_daily(city="Delhi", start="2018-12-20", end="2019-01-06", *, high_future=False):
    dates = pd.date_range(start, end, freq="D")
    frame = pd.DataFrame({"City": city, "Date": dates})
    values = np.arange(len(dates), dtype=float) + 10
    if high_future:
        values[dates >= pd.Timestamp("2019-01-01")] = 100000
    for column in preprocessing.POLLUTANTS:
        frame[column] = values
    frame["AQI"] = values * 2
    frame["AQI_Bucket"] = [config.CATEGORY_ORDER[i % 6] for i in range(len(dates))]
    frame["Xylene"] = 999
    return frame


def history_and_features(raw):
    imputer = preprocessing.fit_imputer(raw)
    panel = make_daily_history(raw, imputer)
    return panel, preprocessing.feature_columns()


def test_sequence_length_order_origin_end_and_target_split():
    raw = raw_daily()
    panel, features = history_and_features(raw)
    sequences, counts = build_sequence_splits(raw, panel, features, 3)
    train = sequences["train"]
    assert train.X.shape[1:] == (3, 76)
    assert len(train.metadata) == len(train.y)
    assert (train.metadata.target_date == train.metadata.origin_date + pd.Timedelta(days=1)).all()
    assert train.metadata.target_date.max() <= pd.Timestamp(config.TRAIN_END)
    row = train.metadata.iloc[-1]
    window = train.X[-1]
    aqi_index = features.index("AQI")
    assert window[-1, aqi_index] == panel.loc[
        panel.Date.eq(row.origin_date), "AQI"].iloc[0]
    dates_in_window = pd.date_range(end=row.origin_date, periods=3, freq="D")
    assert window[:, features.index("day_of_week")].tolist() == dates_in_window.day_of_week.tolist()
    assert set(counts.split) == {"train", "validation", "test"}
    assert sequences["validation"].metadata.target_date.min() >= pd.Timestamp(config.VAL_START)


def test_sequences_never_mix_cities():
    delhi = raw_daily("Delhi", "2018-12-20", "2019-01-06")
    mumbai = raw_daily("Mumbai", "2018-12-20", "2019-01-06")
    mumbai[preprocessing.POLLUTANTS] = mumbai[preprocessing.POLLUTANTS] + 500
    mumbai["AQI"] += 1000
    raw = pd.concat([delhi, mumbai], ignore_index=True)
    panel, features = history_and_features(raw)
    sequences, _ = build_sequence_splits(raw, panel, features, 3)
    city_d = features.index("city_Delhi")
    city_m = features.index("city_Mumbai")
    for split in sequences.values():
        for i, city in enumerate(split.metadata.City):
            col = city_d if city == "Delhi" else city_m
            assert np.all(split.X[i, :, col] == 1)


def test_missing_calendar_day_is_not_bridged():
    raw = raw_daily("Delhi", "2018-12-27", "2019-01-06")
    raw = raw.loc[raw.Date.ne(pd.Timestamp("2019-01-02"))].reset_index(drop=True)
    panel, features = history_and_features(raw)
    sequences, _ = build_sequence_splits(raw, panel, features, 3)
    all_metadata = pd.concat([split.metadata for split in sequences.values()], ignore_index=True)
    assert pd.Timestamp("2019-01-03") not in set(all_metadata.origin_date)
    assert pd.Timestamp("2019-01-04") not in set(all_metadata.origin_date)
    assert pd.Timestamp("2019-01-05") in set(all_metadata.origin_date)


def test_future_feature_changes_do_not_change_earlier_sequence_inputs():
    raw = raw_daily("Delhi", "2018-12-20", "2019-01-06")
    changed = raw.copy()
    future_mask = changed.Date.gt(pd.Timestamp("2018-12-28"))
    changed.loc[future_mask, "AQI"] += 100000
    changed.loc[future_mask, "PM2.5"] += 100000
    panel_a, features = history_and_features(raw)
    panel_b, _ = history_and_features(changed)
    sequences_a, _ = build_sequence_splits(raw, panel_a, features, 3,
                                           split_names=("train", "validation"))
    sequences_b, _ = build_sequence_splits(changed, panel_b, features, 3,
                                           split_names=("train", "validation"))
    target_origin = pd.Timestamp("2018-12-28")
    pos_a = sequences_a["train"].metadata.index[sequences_a["train"].metadata.origin_date.eq(target_origin)][0]
    pos_b = sequences_b["train"].metadata.index[sequences_b["train"].metadata.origin_date.eq(target_origin)][0]
    assert np.array_equal(sequences_a["train"].X[pos_a], sequences_b["train"].X[pos_b])


def test_scaler_uses_only_training_origin_observations_and_keeps_binary_flags():
    raw = raw_daily("Delhi", "2018-12-20", "2019-01-06", high_future=True)
    panel, features = history_and_features(raw)
    scaler, columns, metadata = fit_training_scaler(raw, panel, features)
    aqi_i = columns.index("AQI")
    training_values = raw.loc[raw.Date.le(pd.Timestamp("2018-12-30")), "AQI"].to_numpy()
    assert scaler.mean_[aqi_i] == pytest.approx(training_values.mean())
    assert metadata["fit_origin_date_max"] == "2018-12-30"
    assert "city_Delhi" not in columns
    assert "PM10_was_missing" not in columns
    transformed = apply_scaler(panel, scaler, columns)
    assert set(transformed["city_Delhi"].unique()).issubset({0, 1})


def test_class_weights_are_training_label_frequency_weights():
    y = np.array([0, 0, 1, 2, 2, 2, 5])
    weights = training_class_weights(y).numpy()
    assert weights[0] == pytest.approx(7 / (4 * 2))
    assert weights[1] == pytest.approx(7 / 4)
    assert weights[2] == pytest.approx(7 / (4 * 3))
    assert weights[3] == 0


def test_tcn_has_six_outputs_and_causal_convolution():
    torch.manual_seed(9)
    model = AQITCN(input_features=4, num_classes=6, channels=(4, 4), dropout=0).eval()
    assert model(torch.zeros(2, 12, 4)).shape == (2, 6)
    convolution = CausalConv1d(1, 1, kernel_size=3, dilation=2).eval()
    x = torch.randn(1, 1, 12)
    changed = x.clone()
    changed[:, :, 8:] += 1000
    with torch.no_grad():
        original_y = convolution(x)
        changed_y = convolution(changed)
    assert torch.allclose(original_y[:, :, :8], changed_y[:, :, :8])


def test_training_is_reproducible_with_same_seed():
    rng = np.random.default_rng(2)
    y = np.arange(24, dtype=np.int64) % 6
    train = SequenceSplit(rng.normal(size=(24, 3, 4)).astype(np.float32), y,
                          pd.DataFrame())
    val_y = np.arange(12, dtype=np.int64) % 6
    validation = SequenceSplit(rng.normal(size=(12, 3, 4)).astype(np.float32), val_y,
                               pd.DataFrame())
    options = {"max_epochs": 2, "patience": 2, "batch_size": 8,
               "channels": [4], "dropout": 0.0, "learning_rate": 0.001}
    first, history_a, _ = train_one_seed(train, validation, 3, 77,
                                         training_config=options, device=torch.device("cpu"))
    second, history_b, _ = train_one_seed(train, validation, 3, 77,
                                          training_config=options, device=torch.device("cpu"))
    pdt.assert_frame_equal(history_a, history_b)
    for key in first.state_dict():
        assert torch.equal(first.state_dict()[key], second.state_dict()[key])


def test_city_with_insufficient_history_has_zero_usable_sequences():
    raw = raw_daily("Delhi", "2018-12-28", "2018-12-29")
    panel, features = history_and_features(raw)
    sequences, counts = build_sequence_splits(raw, panel, features, 3)
    assert all(len(split.y) == 0 for split in sequences.values())
    assert counts.usable_sequences.sum() == 0
