"""Milestone 3 baseline, feature guards, and evaluation checks."""
import inspect

import numpy as np
import pandas as pd

from configs import config
from src import baseline, evaluate, train_models


def test_persistence_baseline_aligns_current_label_by_city_and_origin_date():
    processed = pd.DataFrame({
        "City": ["Delhi", "Mumbai"],
        "Date": pd.to_datetime(["2019-01-01", "2019-01-01"]),
        "target_date": pd.to_datetime(["2019-01-02", "2019-01-02"]),
        "target": ["Moderate", "Poor"],
    })
    raw = pd.DataFrame({
        "City": ["Delhi", "Delhi", "Mumbai", "Mumbai"],
        "Date": pd.to_datetime(["2019-01-01", "2019-01-02", "2019-01-01", "2019-01-02"]),
        "AQI_Bucket": ["Good", "Moderate", "Satisfactory", "Poor"],
    })
    predicted = baseline.align_current_categories(processed, raw)
    assert predicted.tolist() == ["Good", "Satisfactory"]


def test_class_order_is_the_configured_pollution_order():
    assert config.CATEGORY_ORDER == ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
    metrics = evaluate.evaluate_predictions(config.CATEGORY_ORDER, config.CATEGORY_ORDER)
    assert metrics["class_order"] == config.CATEGORY_ORDER


def test_feature_and_target_separation_and_schema_order():
    features = train_models.read_feature_schema()
    assert len(features) == 76
    assert "target" not in features
    assert "AQI_Bucket" not in features
    assert "current_category" not in features
    frame = pd.DataFrame({name: [1.0] for name in features})
    frame["target"] = ["Good"]
    x = train_models.feature_matrix(frame, features)
    assert list(x.columns) == features
    assert len(x.columns) == 76


def test_processed_feature_columns_match_across_splits_and_are_finite():
    features = train_models.read_feature_schema()
    frames = [train_models.load_split(name, features) for name in ("train", "validation", "test")]
    assert [len(frame) for frame in frames] == [12820, 5836, 2941]
    assert all(list(frame.columns[4:]) == features for frame in frames)
    for frame in frames:
        assert np.isfinite(frame[features].to_numpy(dtype=float)).all()


def test_evaluation_metrics_use_explicit_confusion_and_ordinal_accuracy():
    actual = config.CATEGORY_ORDER
    predicted = ["Good", "Moderate", "Moderate", "Poor", "Poor", "Severe"]
    metrics = evaluate.evaluate_predictions(actual, predicted)
    assert metrics["accuracy"] == 4 / 6
    assert metrics["within_one_category_accuracy"] == 1.0
    assert metrics["confusion_matrix"][0][0] == 1
    assert metrics["per_category"]["Good"]["support"] == 1
    assert metrics["macro_f1"] < 1


def test_training_function_has_no_validation_or_test_inputs(monkeypatch):
    calls = []

    class FakeEstimator:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, X, y, **kwargs):
            calls.append((len(X), np.asarray(y).copy(), kwargs))
            if "sample_weight" in kwargs:
                assert len(kwargs["sample_weight"]) == len(y)
            return self

    monkeypatch.setattr(train_models, "RandomForestClassifier", FakeEstimator)
    monkeypatch.setattr(train_models, "XGBClassifier", FakeEstimator)
    X = pd.DataFrame({"f": [0.0, 1.0, 2.0, 3.0]})
    y = pd.Series(["Good", "Moderate", "Poor", "Severe"])
    train_models.fit_classifiers(X, y)
    assert len(inspect.signature(train_models.fit_classifiers).parameters) == 2
    assert [call[0] for call in calls] == [4, 4]
    assert calls[0][1].tolist() == y.tolist()
    assert calls[1][1].tolist() == [0, 2, 3, 5]
