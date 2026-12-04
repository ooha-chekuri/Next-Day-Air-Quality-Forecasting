import pandas as pd
import pytest

from src.error_analysis import (PERIODS, common_rows, metric_values, normalize_predictions,
                                period_for)
from configs import config


def test_category_order_and_within_one_accuracy():
    assert config.CATEGORY_ORDER == ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
    result = metric_values(["Good", "Good", "Severe"], ["Satisfactory", "Poor", "Poor"])
    assert result["within_one_category_accuracy"] == pytest.approx(1 / 3)


def test_period_boundaries_and_transition():
    assert period_for("2020-01-01") == "pre_lockdown"
    assert period_for("2020-02-29") == "pre_lockdown"
    assert period_for("2020-03-01") == "transition"
    assert period_for("2020-03-24") == "transition"
    assert period_for("2020-03-25") == "lockdown"
    assert period_for("2020-05-31") == "lockdown"
    assert period_for("2020-06-01") == "post_lockdown"
    assert period_for("2020-07-01") == "post_lockdown"
    assert len(PERIODS) == 4


def test_normalizes_distinct_prediction_schemas():
    tabular = pd.DataFrame({"City": ["Delhi"], "Date": ["2020-02-01"],
                            "target_date": ["2020-02-02"], "target": ["Poor"],
                            "prediction": ["Moderate"]})
    tcn = pd.DataFrame({"City": ["Delhi"], "origin_date": ["2020-02-01"],
                        "target_date": ["2020-02-02"], "actual": ["Poor"],
                        "predicted": ["Moderate"]})
    a = normalize_predictions(tabular, "xgboost", "test")
    b = normalize_predictions(tcn, "tcn_30d", "test")
    shared_fields = ["City", "origin_date", "target_date", "actual", "predicted", "split"]
    assert a.loc[0, shared_fields].to_dict() == b.loc[0, shared_fields].to_dict()
    assert a.loc[0, "model"] == "xgboost"
    assert b.loc[0, "model"] == "tcn_30d"


def test_common_row_comparison_excludes_missing_model_rows():
    a = pd.DataFrame({"City": ["Delhi", "Mumbai"], "target_date": ["2020-01-01", "2020-01-01"]})
    b = pd.DataFrame({"City": ["Delhi"], "target_date": ["2020-01-01"]})
    result = common_rows({"a": a, "b": b})
    assert len(result["a"]) == len(result["b"]) == 1
    assert result["a"].iloc[0].City == "Delhi"


def test_metric_category_support_includes_absent_classes():
    result = metric_values(["Good", "Good"], ["Good", "Poor"])
    assert result["per_category"]["Good"]["support"] == 2
    assert result["per_category"]["Poor"]["support"] == 0
