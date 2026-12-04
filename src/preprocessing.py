"""Milestone 2 preprocessing for next-day AQI category forecasting.

All transformations are deterministic. Imputation fallback values are fitted
from training-origin feature history only, and temporal features are built
inside each city's complete daily calendar.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config  # noqa: E402
from src import data_loader  # noqa: E402

POLLUTANTS = [c for c in config.POLLUTANT_COLUMNS if c != "Xylene"]
BASE_FEATURES = POLLUTANTS + [config.AQI_COL]
LAGS = (1, 3, 7)
ROLLING_WINDOWS = (3, 7, 14)
MISSING_INDICATORS = ("PM10", "NH3")
SPLITS = ("train", "validation", "test")


def _split_for_target_date(dates: pd.Series) -> pd.Series:
    """Assign the partition from the label's date, never its origin date."""
    dates = pd.to_datetime(dates)
    split = pd.Series("outside", index=dates.index, dtype="object")
    split.loc[dates <= pd.Timestamp(config.TRAIN_END)] = "train"
    split.loc[dates.between(config.VAL_START, config.VAL_END)] = "validation"
    split.loc[dates.between(config.TEST_START, config.TEST_END)] = "test"
    return split


def make_examples(raw: pd.DataFrame) -> pd.DataFrame:
    """Build next-day targets and retain valid, consecutive labeled pairs."""
    required = [config.CITY_COL, config.DATE_COL, config.BUCKET_COL, *BASE_FEATURES]
    missing = sorted(set(required) - set(raw.columns))
    if missing:
        raise ValueError(f"Input data is missing columns: {missing}")
    d = raw.loc[raw[config.CITY_COL].isin(config.EXPECTED_SELECTED_CITIES), required].copy()
    d[config.DATE_COL] = pd.to_datetime(d[config.DATE_COL], errors="raise")
    if d.duplicated([config.CITY_COL, config.DATE_COL]).any():
        raise ValueError("Duplicate (City, Date) rows prevent unambiguous target alignment")
    d = d.sort_values([config.CITY_COL, config.DATE_COL]).reset_index(drop=True)
    grouped = d.groupby(config.CITY_COL, sort=False)
    d["target"] = grouped[config.BUCKET_COL].shift(-1)
    d["target_date"] = grouped[config.DATE_COL].shift(-1)
    d["target_date"] = pd.to_datetime(d["target_date"])
    consecutive = (d["target_date"] - d[config.DATE_COL]).dt.days.eq(1)
    valid = d[config.BUCKET_COL].notna() & d["target"].notna() & consecutive
    d = d.loc[valid].copy()
    d["split"] = _split_for_target_date(d["target_date"])
    return d.loc[d["split"].isin(SPLITS)].reset_index(drop=True)


def fit_imputer(raw: pd.DataFrame) -> dict:
    """Fit medians from full raw feature history on training-origin dates.

    AQI category labels are deliberately not consulted here. Feature history
    from dates without a usable label pair can still supply a measured value
    for a later training feature row or contribute to training medians.
    """
    required = [config.CITY_COL, config.DATE_COL, *BASE_FEATURES]
    missing = sorted(set(required) - set(raw.columns))
    if missing:
        raise ValueError(f"Input data is missing columns needed for imputation: {missing}")
    history = raw.loc[raw[config.CITY_COL].isin(config.EXPECTED_SELECTED_CITIES), required].copy()
    history[config.DATE_COL] = pd.to_datetime(history[config.DATE_COL], errors="raise")
    if history.duplicated([config.CITY_COL, config.DATE_COL]).any():
        raise ValueError("Duplicate (City, Date) rows prevent imputation fitting")
    # A training example's origin is one day before its training target date.
    # Date 2018-12-31 predicts a 2019 target, so it is excluded from fitting.
    last_training_origin = pd.Timestamp(config.TRAIN_END) - pd.Timedelta(days=1)
    per_city_values: dict[str, pd.DataFrame] = {}
    fit_feature_rows = 0
    for city, group in history.groupby(config.CITY_COL):
        group = group.set_index(config.DATE_COL).sort_index()
        group = group.loc[group.index <= last_training_origin]
        if group.empty:
            continue
        calendar = pd.date_range(group.index.min(), group.index.max(), freq="D")
        values = group[BASE_FEATURES].apply(pd.to_numeric, errors="coerce").reindex(calendar)
        values = values.ffill(limit=3)
        # Include every raw calendar day in the training-origin range, even
        # when its AQI_Bucket is missing or it cannot form a target pair.
        per_city_values[str(city)] = values
        fit_feature_rows += len(values)
    if not per_city_values:
        raise ValueError("No training-origin feature history available to fit imputation")
    per_city: dict[str, dict[str, float]] = {}
    overall: dict[str, float] = {}
    for col in BASE_FEATURES:
        values = pd.concat([frame[col] for frame in per_city_values.values()], ignore_index=True)
        median = values.median()
        if pd.isna(median):
            raise ValueError(f"Training data has no observed values for {col}")
        overall[col] = float(median)
        per_city[col] = {}
        for city, values_by_city in per_city_values.items():
            city_median = values_by_city[col].median()
            if pd.notna(city_median):
                per_city[col][str(city)] = float(city_median)
    return {"features": BASE_FEATURES, "overall_medians": overall,
            "city_medians": per_city, "fit_rows": int(fit_feature_rows),
            "fit_target_date_max": config.TRAIN_END,
            "fit_origin_date_max": last_training_origin.date().isoformat(),
            "method": "city median, then overall training median after 3-day forward fill"}


def _make_daily_panel(raw: pd.DataFrame, imputer: dict) -> pd.DataFrame:
    """Expand each city to daily rows; forward fill at most 3 days, then median."""
    cities = raw.loc[raw[config.CITY_COL].isin(config.EXPECTED_SELECTED_CITIES)]
    out = []
    for city in config.EXPECTED_SELECTED_CITIES:
        g = cities.loc[cities[config.CITY_COL].eq(city)].copy()
        if g.empty:
            continue
        g[config.DATE_COL] = pd.to_datetime(g[config.DATE_COL])
        g = g.set_index(config.DATE_COL).sort_index()
        # Reindexing makes a missing calendar day an actual gap, so shift(1)
        # and rolling windows represent calendar days rather than prior rows.
        calendar = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(calendar)
        g.index.name = config.DATE_COL
        g[config.CITY_COL] = city
        original_missing = {c: g[c].isna().astype("int8") for c in MISSING_INDICATORS}
        for col in BASE_FEATURES:
            g[col] = pd.to_numeric(g[col], errors="coerce")
            g[col] = g[col].ffill(limit=3)
            fallback = imputer["city_medians"].get(col, {}).get(str(city), imputer["overall_medians"][col])
            g[col] = g[col].fillna(fallback)
        for col, indicator in original_missing.items():
            g[f"{col}_was_missing"] = indicator
        grouped_features = g[BASE_FEATURES]
        for col in BASE_FEATURES:
            for lag in LAGS:
                lag_name = f"{col}_lag_{lag}d"
                fallback = imputer["city_medians"].get(col, {}).get(str(city), imputer["overall_medians"][col])
                g[lag_name] = grouped_features[col].shift(lag).fillna(fallback)
        for col in ("PM2.5", config.AQI_COL):
            for window in ROLLING_WINDOWS:
                g[f"{col}_rolling_mean_{window}d"] = grouped_features[col].rolling(
                    window=window, min_periods=1
                ).mean()
        month = g.index.month.to_numpy()
        g["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
        g["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
        g["day_of_week"] = g.index.day_of_week.astype("int8")
        out.append(g.reset_index())
    panel = pd.concat(out, ignore_index=True)
    for city in config.EXPECTED_SELECTED_CITIES:
        panel[f"city_{city}"] = panel[config.CITY_COL].eq(city).astype("int8")
    return panel


def feature_columns() -> list[str]:
    columns = list(BASE_FEATURES)
    columns += [f"{c}_was_missing" for c in MISSING_INDICATORS]
    columns += [f"{c}_lag_{lag}d" for c in BASE_FEATURES for lag in LAGS]
    columns += [f"{c}_rolling_mean_{window}d" for c in ("PM2.5", config.AQI_COL) for window in ROLLING_WINDOWS]
    columns += ["month_sin", "month_cos", "day_of_week"]
    columns += [f"city_{city}" for city in config.EXPECTED_SELECTED_CITIES]
    return columns


def build_processed_splits(raw: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict]:
    """Build fully imputed, leakage-checked train/validation/test feature sets."""
    examples = make_examples(raw)
    imputer = fit_imputer(raw)
    panel = _make_daily_panel(raw, imputer)
    rows = examples[[config.CITY_COL, config.DATE_COL, "target", "target_date", "split"]]
    data = rows.merge(panel, on=[config.CITY_COL, config.DATE_COL], validate="one_to_one")
    features = feature_columns()
    if data[features].isna().any().any():
        bad = data[features].columns[data[features].isna().any()].tolist()
        raise AssertionError(f"Unexpected missing engineered features: {bad}")
    if data["target"].isna().any():
        raise AssertionError("Targets must never be imputed")
    # Assert all rows are future-label aligned and no target/AQI_Bucket enters X.
    if not (data["target_date"] == data[config.DATE_COL] + pd.Timedelta(days=1)).all():
        raise AssertionError("A target date is not exactly one day after its origin")
    if "target" in features or config.BUCKET_COL in features:
        raise AssertionError("Target leakage in feature schema")
    splits = {name: data.loc[data["split"].eq(name),
                             [config.CITY_COL, config.DATE_COL, "target_date", "target", *features]]
              .reset_index(drop=True) for name in SPLITS}
    return splits, imputer


def save_outputs(splits: dict[str, pd.DataFrame], imputer: dict,
                 clean_dir: Path = config.DATA_CLEAN,
                 metrics_dir: Path = config.METRICS_DIR,
                 figures_dir: Path = config.FIGURES_DIR) -> dict:
    """Write processed partitions, JSON artifacts, summary, and class chart."""
    clean_dir, metrics_dir, figures_dir = Path(clean_dir), Path(metrics_dir), Path(figures_dir)
    clean_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in splits.items():
        frame.to_csv(clean_dir / f"{name}.csv", index=False)
    (clean_dir / "preprocessing_artifacts.json").write_text(json.dumps(imputer, indent=2) + "\n", encoding="utf-8")
    schema = {"feature_names": feature_columns(), "feature_count": len(feature_columns()),
              "identifier_columns": [config.CITY_COL, config.DATE_COL, "target_date"],
              "target_column": "target", "target_categories": config.CATEGORY_ORDER}
    (clean_dir / "feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    summary = {
        "milestone": 2,
        "selected_cities": config.EXPECTED_SELECTED_CITIES,
        "dropped_columns": ["Xylene", config.BUCKET_COL],
        "target": "next-day AQI_Bucket shifted within city",
        "split_basis": "target_date",
        "split_row_counts": {k: int(len(v)) for k, v in splits.items()},
        "feature_count": len(features := feature_columns()),
        "feature_names": features,
        "imputation": {"forward_fill_limit_days": 3, "backfill": False,
                       "fallback_fit_split": "train", "fallback_fit_rows": imputer["fit_rows"],
                       "missingness_indicators": [f"{c}_was_missing" for c in MISSING_INDICATORS]},
    }
    (metrics_dir / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (metrics_dir / "preprocessing_summary.md").write_text(
        "# Milestone 2: preprocessing summary\n\n" +
        "| Split | Rows |\n|---|---:|\n" +
        "".join(f"| {name.title()} | {len(splits[name])} |\n" for name in SPLITS) +
        f"\nFeature count: {len(features)}. Imputation fit on {imputer['fit_rows']} training rows.\n",
        encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        train_counts = splits["train"]["target"].value_counts().reindex(config.CATEGORY_ORDER, fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 4))
        train_counts.plot.bar(ax=ax, color="#4c78a8")
        ax.set(title="Training target category distribution", xlabel="AQI category", ylabel="Rows")
        fig.tight_layout()
        fig.savefig(figures_dir / "preprocessing_train_target_distribution.png", dpi=150)
        plt.close(fig)
    except ImportError:
        pass
    return summary


def run_preprocessing() -> dict:
    """Load the original dataset through the Milestone 1 loader and process it."""
    raw_path = data_loader.find_city_day_csv()
    raw = data_loader.load_city_day(raw_path)
    splits, imputer = build_processed_splits(raw)
    return save_outputs(splits, imputer)


if __name__ == "__main__":
    result = run_preprocessing()
    print(json.dumps({"split_row_counts": result["split_row_counts"],
                      "feature_count": result["feature_count"]}, indent=2))
