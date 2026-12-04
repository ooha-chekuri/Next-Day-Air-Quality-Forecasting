import numpy as np
import pandas as pd
import pytest
import torch

from configs import config
from src.inference import (InferenceBundle, expected_features, make_tcn_window,
                           predict_origin, predict_probabilities, select_feature_row)


class DummyEstimator:
    def __init__(self, classes, probabilities, expected_columns=None):
        self.classes_ = np.asarray(classes)
        self.probabilities = np.asarray(probabilities)
        self.expected_columns = expected_columns

    def predict_proba(self, x):
        if self.expected_columns is not None:
            assert list(x.columns) == self.expected_columns
        return self.probabilities


class IdentityScaler:
    def transform(self, values):
        return np.asarray(values)


class DummyTCN(torch.nn.Module):
    def forward(self, x):
        return torch.tensor([[0., 0., 0., 2., 0., 0.]], dtype=torch.float32).repeat(x.shape[0], 1)


def test_expected_features_rejects_target_and_wrong_schema():
    assert expected_features({"feature_names": [f"f{i}" for i in range(76)]})[0] == "f0"
    with pytest.raises(ValueError, match="approved 76-feature"):
        expected_features({"feature_names": ["x"]})
    with pytest.raises(ValueError, match="Target information"):
        expected_features({"feature_names": ["target", *[f"f{i}" for i in range(75)]]})


def test_select_feature_row_preserves_requested_order_and_rejects_missing_origin():
    panel = pd.DataFrame({"City": ["Delhi"], "Date": ["2020-01-01"], "second": [2.], "first": [1.]})
    selected = select_feature_row(panel, "Delhi", "2020-01-01", ["first", "second"])
    assert selected.iloc[0].tolist() == [1., 2.]
    with pytest.raises(ValueError, match="No feature history"):
        select_feature_row(panel, "Delhi", "2020-01-02", ["first", "second"])


def test_tcn_window_is_city_local_and_past_only():
    dates = pd.date_range("2020-01-01", periods=4)
    panel = pd.DataFrame([{"City": city, "Date": date, "feature": i + (10 if city == "Mumbai" else 0)}
                          for city in ("Delhi", "Mumbai") for i, date in enumerate(dates)])
    raw = panel[["City", "Date"]].copy()
    seq = make_tcn_window(panel, raw, "Delhi", dates[3], 3, ["feature"])
    assert seq[:, 0].tolist() == [1., 2., 3.]
    with pytest.raises(ValueError, match="missing"):
        make_tcn_window(panel, raw[raw.Date.ne(dates[2])], "Delhi", dates[3], 3, ["feature"])


def test_probability_classes_are_aligned_to_aqicategory_order():
    estimator = DummyEstimator([0, 3], [[0.25, 0.75]], ["feature"])
    probs = predict_probabilities(estimator, pd.DataFrame({"feature": [1]}), config.CATEGORY_ORDER, True)
    assert probs["Good"] == pytest.approx(.25)
    assert probs["Poor"] == pytest.approx(.75)
    assert probs["Severe"] == 0


def test_historical_inference_handles_missing_tcn_history_without_future_features():
    city = "Delhi"
    dates = pd.date_range("2020-01-01", periods=62)
    raw = pd.DataFrame({"City": city, "Date": dates, "AQI": np.arange(62, dtype=float),
                        "AQI_Bucket": ["Moderate"] * 62})
    panel = pd.DataFrame({"City": city, "Date": dates, "feature": np.arange(62, dtype=float),
                          "flag": np.arange(62, dtype=np.int8) % 2})
    bundle = InferenceBundle(
        raw=raw, panel=panel, feature_names=["feature", "flag"], imputer={},
        random_forest=DummyEstimator(config.CATEGORY_ORDER, [[0., 0., 1., 0., 0., 0.]], ["feature", "flag"]),
        xgboost=DummyEstimator(list(range(6)), [[0., 0., 0., 1., 0., 0.]], ["feature", "flag"]),
        tcn_models={"tcn_30d": DummyTCN(), "tcn_60d": DummyTCN()},
        scaler=IdentityScaler(), scaled_columns=["feature"], scaler_schema={})
    result = predict_origin(bundle, city, dates[60])
    assert result["target_date"] == dates[61].date().isoformat()
    assert result["current_aqi"] == 60
    assert result["actual_next_aqi"] == 61
    assert result["predictions"]["random_forest"] == "Moderate"
    assert result["predictions"]["xgboost"] == "Poor"
    assert result["predictions"]["tcn_30d"] == "Poor"
    assert result["predictions"]["tcn_60d"] == "Poor"
    assert result["feature_values"]["feature"] == 60

