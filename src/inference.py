"""Leakage-safe inference helpers backed only by persisted AQI artifacts."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config  # noqa: E402
from src import data_loader, preprocessing  # noqa: E402
from src.tcn_model import AQITCN  # noqa: E402


@dataclass
class InferenceBundle:
    raw: pd.DataFrame
    panel: pd.DataFrame
    feature_names: list[str]
    imputer: dict
    random_forest: object
    xgboost: object
    tcn_models: dict[str, torch.nn.Module]
    scaler: object
    scaled_columns: list[str]
    scaler_schema: dict


def expected_features(metadata: dict) -> list[str]:
    features = metadata.get("feature_names")
    if not isinstance(features, list) or len(features) != 76 or len(set(features)) != 76:
        raise ValueError("Model metadata does not contain the approved 76-feature schema")
    if "target" in features or config.BUCKET_COL in features:
        raise ValueError("Target information is present in model features")
    return features


def select_feature_row(panel: pd.DataFrame, city: str, origin_date,
                       feature_names: list[str]) -> pd.DataFrame:
    """Select a finite, schema-ordered row for a city and origin date."""
    date = pd.Timestamp(origin_date).normalize()
    rows = panel.loc[panel[config.CITY_COL].eq(city) &
                     pd.to_datetime(panel[config.DATE_COL]).eq(date)]
    if rows.empty:
        raise ValueError(f"No feature history for {city} on {date.date()}")
    missing = [name for name in feature_names if name not in rows]
    if missing:
        raise ValueError(f"Feature panel is missing model columns: {missing}")
    x = rows.loc[:, feature_names].astype(float)
    if len(x) != 1 or not np.isfinite(x.to_numpy()).all():
        raise ValueError("Origin features are ambiguous or contain missing/infinite values")
    return x


def make_tcn_window(panel: pd.DataFrame, raw: pd.DataFrame, city: str,
                    origin_date, sequence_length: int,
                    feature_names: list[str]) -> np.ndarray:
    """Return a past-only daily sequence; fail if any original city-day is absent."""
    end = pd.Timestamp(origin_date).normalize()
    start = end - pd.Timedelta(days=sequence_length - 1)
    expected = pd.date_range(start, end, freq="D")
    observed = pd.DatetimeIndex(pd.to_datetime(raw.loc[
        raw[config.CITY_COL].eq(city), config.DATE_COL], errors="coerce").dropna().unique())
    if not set(expected).issubset(set(observed)):
        missing_dates = sorted(set(expected) - set(observed))
        raise ValueError(f"TCN needs {sequence_length} consecutive observed days; missing {len(missing_dates)} date(s)")
    city_panel = panel.loc[panel[config.CITY_COL].eq(city)].copy()
    city_panel[config.DATE_COL] = pd.to_datetime(city_panel[config.DATE_COL])
    seq = city_panel.loc[city_panel[config.DATE_COL].between(start, end)].sort_values(config.DATE_COL)
    if seq[config.DATE_COL].tolist() != list(expected):
        raise ValueError("TCN feature sequence does not exactly cover the requested city/date window")
    values = seq.loc[:, feature_names].to_numpy(dtype=np.float32)
    if values.shape != (sequence_length, len(feature_names)) or not np.isfinite(values).all():
        raise ValueError("TCN sequence has an invalid shape or non-finite values")
    return values


def predict_probabilities(model, x: pd.DataFrame, class_order: list[str],
                          encoded_classes: bool = False) -> dict[str, float]:
    """Predict probabilities and map estimator class IDs to configured labels."""
    values = np.asarray(model.predict_proba(x))[0]
    result = {label: 0.0 for label in class_order}
    for idx, model_class in enumerate(model.classes_):
        label = class_order[int(model_class)] if encoded_classes else str(model_class)
        if label not in result:
            raise ValueError(f"Model returned an unknown class: {label}")
        result[label] = float(values[idx])
    return result


def load_bundle(project_root: Path = config.PROJECT_ROOT) -> InferenceBundle:
    """Load saved models, preprocessing artifacts, raw history, and feature panel."""
    project_root = Path(project_root)
    models_dir = project_root / "results" / "models"
    metadata = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    feature_names = expected_features(metadata)
    schema_path = project_root / "data" / "clean" / "feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if schema.get("feature_names") != feature_names:
        raise ValueError("Persisted preprocessing and model feature order do not match")
    imputer_path = project_root / "data" / "clean" / "preprocessing_artifacts.json"
    imputer = json.loads(imputer_path.read_text(encoding="utf-8"))
    raw = data_loader.load_city_day(project_root / "data" / "raw" / config.CITY_DAY_FILENAME)
    raw = raw.loc[raw[config.CITY_COL].isin(config.EXPECTED_SELECTED_CITIES)].copy()
    panel = preprocessing._make_daily_panel(raw, imputer)
    scaler_schema = json.loads((models_dir / "tcn_feature_schema.json").read_text(encoding="utf-8"))
    if scaler_schema.get("feature_names") != feature_names:
        raise ValueError("TCN and tabular model feature order do not match")
    scaler = joblib.load(models_dir / "tcn_feature_scaler.joblib")
    tcn_models = {}
    for model_name in ("tcn_30d", "tcn_60d"):
        tcn_meta = json.loads((models_dir / f"{model_name}_metadata.json").read_text(encoding="utf-8"))
        checkpoint_path = models_dir / f"{model_name}_best.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model_config = checkpoint.get("model_config", {})
        model = AQITCN(input_features=len(feature_names), num_classes=len(config.CATEGORY_ORDER),
                       channels=tuple(model_config.get("channels", [16, 16, 16, 16])),
                       kernel_size=int(model_config.get("kernel_size", 3)),
                       dropout=float(model_config.get("dropout", 0.2)))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        if int(tcn_meta["sequence_length"]) not in (30, 60):
            raise ValueError(f"Invalid sequence length for {model_name}")
        tcn_models[model_name] = model
    return InferenceBundle(
        raw=raw, panel=panel, feature_names=feature_names, imputer=imputer,
        random_forest=joblib.load(models_dir / "random_forest.joblib"),
        xgboost=joblib.load(models_dir / "xgboost.joblib"),
        tcn_models=tcn_models, scaler=scaler,
        scaled_columns=scaler_schema["scaled_columns"], scaler_schema=scaler_schema)


def _raw_day(raw: pd.DataFrame, city: str, date: pd.Timestamp):
    matches = raw.loc[raw[config.CITY_COL].eq(city) &
                      pd.to_datetime(raw[config.DATE_COL]).eq(date)]
    return None if matches.empty else matches.iloc[0]


def predict_origin(bundle: InferenceBundle, city: str, origin_date) -> dict:
    """Generate available predictions at one date, using no post-origin features."""
    if city not in config.EXPECTED_SELECTED_CITIES:
        raise ValueError(f"Unsupported city: {city}")
    origin = pd.Timestamp(origin_date).normalize()
    current = _raw_day(bundle.raw, city, origin)
    if current is None:
        raise ValueError(f"No raw historical record for {city} on {origin.date()}")
    x = select_feature_row(bundle.panel, city, origin, bundle.feature_names)
    probabilities: dict[str, dict[str, float] | None] = {}
    predictions: dict[str, str | None] = {}
    for name, model in (("random_forest", bundle.random_forest), ("xgboost", bundle.xgboost)):
        probs = predict_probabilities(model, x, config.CATEGORY_ORDER, encoded_classes=(name == "xgboost"))
        probabilities[name] = probs
        predictions[name] = max(probs, key=probs.get)
    current_category = current.get(config.BUCKET_COL)
    if pd.isna(current_category) or current_category not in config.CATEGORY_ORDER:
        predictions["persistence"] = None
        probabilities["persistence"] = None
    else:
        predictions["persistence"] = str(current_category)
        probabilities["persistence"] = {c: float(c == current_category) for c in config.CATEGORY_ORDER}

    tcn_meta = {}
    for name, length in (("tcn_30d", 30), ("tcn_60d", 60)):
        try:
            sequence = make_tcn_window(bundle.panel, bundle.raw, city, origin,
                                       length, bundle.feature_names)
            sequence_frame = pd.DataFrame(sequence, columns=bundle.feature_names)
            scaled_values = sequence_frame.to_numpy(dtype=np.float64).copy()
            scaled_frame = sequence_frame.copy()
            column_positions = [bundle.feature_names.index(name) for name in bundle.scaled_columns]
            scaled_values[:, column_positions] = bundle.scaler.transform(
                sequence_frame.loc[:, bundle.scaled_columns].to_numpy(dtype=np.float64))
            scaled_frame = pd.DataFrame(scaled_values, columns=bundle.feature_names)
            tensor = torch.from_numpy(scaled_frame.to_numpy(dtype=np.float32).copy()[None, :, :])
            with torch.no_grad():
                probs_array = torch.softmax(bundle.tcn_models[name](tensor), dim=1)[0].numpy()
            probs = {label: float(probs_array[i]) for i, label in enumerate(config.CATEGORY_ORDER)}
            probabilities[name] = probs
            predictions[name] = max(probs, key=probs.get)
            tcn_meta[name] = None
        except ValueError as exc:
            predictions[name], probabilities[name] = None, None
            tcn_meta[name] = str(exc)
    following = _raw_day(bundle.raw, city, origin + pd.Timedelta(days=1))
    return {
        "city": city, "origin_date": origin.date().isoformat(),
        "target_date": (origin + pd.Timedelta(days=1)).date().isoformat(),
        "current_aqi": None if pd.isna(current.get(config.AQI_COL)) else float(current[config.AQI_COL]),
        "current_category": None if pd.isna(current_category) else str(current_category),
        "actual_next_aqi": None if following is None or pd.isna(following.get(config.AQI_COL)) else float(following[config.AQI_COL]),
        "actual_next_category": None if following is None or pd.isna(following.get(config.BUCKET_COL)) else str(following[config.BUCKET_COL]),
        "predictions": predictions, "probabilities": probabilities,
        "tcn_unavailable_reasons": tcn_meta,
        "feature_values": x.iloc[0].to_dict(),
    }


def main() -> None:
    bundle = load_bundle()
    print(f"Loaded inference artifacts: {len(bundle.feature_names)} features, {len(bundle.raw)} raw rows")


if __name__ == "__main__":
    main()
