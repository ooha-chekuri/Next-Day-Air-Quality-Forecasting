import pytest

from src.explainability import GROUP_ORDER, booster_gain_importance, feature_group


class FakeBooster:
    def get_score(self, importance_type):
        assert importance_type == "gain"
        return {"PM2.5": 3.0, "f1": 1.0}


class FakeXGBoost:
    def get_booster(self):
        return FakeBooster()


def test_feature_groups_cover_configured_feature_types():
    observed = {
        feature_group("PM2.5"): "Pollutant measurements",
        feature_group("AQI_lag_1d"): "AQI history",
        feature_group("NO2_lag_7d"): "Lag features",
        feature_group("PM2.5_rolling_mean_3d"): "Rolling averages",
        feature_group("month_sin"): "Calendar features",
        feature_group("city_Delhi"): "City features",
        feature_group("PM10_was_missing"): "Missingness indicators",
    }
    assert len(observed) == len(GROUP_ORDER)


def test_native_gain_maps_model_indices_and_keeps_zero_importance_features():
    result = booster_gain_importance(FakeXGBoost(), ["PM2.5", "NO2_lag_1d", "CO"])
    assert result.iloc[0].feature == "PM2.5"
    assert result.set_index("feature").loc["NO2_lag_1d", "gain"] == 1
    assert result.set_index("feature").loc["CO", "gain"] == 0
    assert result.gain_share.sum() == pytest.approx(1)

