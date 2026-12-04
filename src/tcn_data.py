"""Daily history, training-only scaling, and city-safe TCN sequences."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config  # noqa: E402
from src import preprocessing  # noqa: E402

SPLITS = ("train", "validation", "test")


@dataclass
class SequenceSplit:
    """Feature tensor, integer labels, and row identifiers for one split."""

    X: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame


def make_daily_history(raw: pd.DataFrame, imputer: dict) -> pd.DataFrame:
    """Reuse Milestone 2's label-free, past-only daily feature panel."""
    return preprocessing._make_daily_panel(raw, imputer)


def scaler_columns(feature_names: list[str]) -> list[str]:
    """Standardize continuous features; retain binary indicators as 0/1."""
    return [name for name in feature_names
            if not name.startswith("city_") and not name.endswith("_was_missing")]


def fit_training_scaler(raw: pd.DataFrame, panel: pd.DataFrame,
                        feature_names: list[str]) -> tuple[StandardScaler, list[str], dict]:
    """Fit StandardScaler on observed training-origin feature rows only.

    Training origin dates end one day before TRAIN_END because the paired
    target date determines the split. Raw days without AQI labels are included.
    """
    last_origin = pd.Timestamp(config.TRAIN_END) - pd.Timedelta(days=1)
    observed = raw.loc[raw[config.CITY_COL].isin(config.EXPECTED_SELECTED_CITIES),
                       [config.CITY_COL, config.DATE_COL]].copy()
    observed[config.DATE_COL] = pd.to_datetime(observed[config.DATE_COL])
    observed = observed.loc[observed[config.DATE_COL] <= last_origin].drop_duplicates()
    training_history = observed.merge(panel, on=[config.CITY_COL, config.DATE_COL],
                                      how="inner", validate="one_to_one")
    if training_history.empty:
        raise ValueError("No observed training-period feature rows available to fit scaler")
    columns = scaler_columns(feature_names)
    scaler = StandardScaler()
    scaler.fit(training_history[columns].to_numpy(dtype=np.float64))
    metadata = {"fit_rows": int(len(training_history)),
                "fit_origin_date_max": last_origin.date().isoformat(),
                "fit_includes_unlabeled_feature_days": True,
                "scaled_columns": columns,
                "passthrough_binary_columns": [c for c in feature_names if c not in columns]}
    return scaler, columns, metadata


def apply_scaler(panel: pd.DataFrame, scaler: StandardScaler,
                 columns: list[str]) -> pd.DataFrame:
    """Apply a fitted scaler without refitting, preserving remaining columns."""
    result = panel.copy()
    values = scaler.transform(result[columns].to_numpy(dtype=np.float64))
    # Replace whole columns so integer input dtypes (for example day_of_week)
    # are promoted to float instead of being assigned into an int block.
    result[columns] = pd.DataFrame(values, index=result.index, columns=columns)
    return result


def build_sequence_splits(raw: pd.DataFrame, panel: pd.DataFrame,
                          feature_names: list[str], sequence_length: int,
                          split_names: tuple[str, ...] = SPLITS) -> tuple[dict[str, SequenceSplit], pd.DataFrame]:
    """Build fixed-length windows from real consecutive city dates.

    The input ends on origin_date. Only supervised next-day examples made by
    Milestone 2 provide targets and partitions; unlabeled raw rows are available
    as historical input timesteps but never receive an invented label.
    """
    if sequence_length < 1:
        raise ValueError("sequence_length must be positive")
    target_source = raw
    if "test" not in split_names:
        target_source = raw.loc[pd.to_datetime(raw[config.DATE_COL]) <= pd.Timestamp(config.VAL_END)].copy()
    examples = preprocessing.make_examples(target_source)
    origin = examples[[config.CITY_COL, config.DATE_COL, "target_date", "target", "split"]].copy()
    origin[config.DATE_COL] = pd.to_datetime(origin[config.DATE_COL])
    origin["target_date"] = pd.to_datetime(origin["target_date"])
    if not (origin["target_date"] == origin[config.DATE_COL] + pd.Timedelta(days=1)).all():
        raise AssertionError("Target date is not the next calendar day")
    observed_dates = {
        city: set(pd.to_datetime(group[config.DATE_COL]).tolist())
        for city, group in target_source.loc[target_source[config.CITY_COL].isin(config.EXPECTED_SELECTED_CITIES)]
        .groupby(config.CITY_COL)
    }
    # Build compact NumPy city panels once. Repeated pandas label indexing for
    # every overlapping window is prohibitively slow at project scale.
    history = {}
    for city, group in panel.groupby(config.CITY_COL):
        group = group.sort_values(config.DATE_COL).reset_index(drop=True)
        dates = pd.DatetimeIndex(group[config.DATE_COL])
        city_observed = observed_dates.get(city, set())
        observed_mask = np.fromiter((date in city_observed for date in dates),
                                    dtype=bool, count=len(dates))
        history[city] = (dates, group[feature_names].to_numpy(dtype=np.float32),
                         {pd.Timestamp(date): i for i, date in enumerate(dates)}, observed_mask)
    class_index = {label: i for i, label in enumerate(config.CATEGORY_ORDER)}
    result: dict[str, SequenceSplit] = {}
    count_rows = []
    if not set(split_names).issubset(SPLITS):
        raise ValueError(f"Unknown sequence split in {split_names}")
    for split_name in split_names:
        split_examples = origin.loc[origin["split"].eq(split_name)].sort_values(
            [config.CITY_COL, config.DATE_COL])
        sequences: list[np.ndarray] = []
        labels: list[int] = []
        metadata_rows: list[dict] = []
        usable_by_city: dict[str, int] = {}
        target_by_city = split_examples.groupby(config.CITY_COL).size().to_dict()
        for city in config.EXPECTED_SELECTED_CITIES:
            group = split_examples.loc[split_examples[config.CITY_COL].eq(city)]
            usable = 0
            city_history = history.get(city)
            for row in group.itertuples(index=False):
                origin_date = pd.Timestamp(getattr(row, config.DATE_COL))
                if city_history is None:
                    continue
                dates, feature_values, date_positions, observed_mask = city_history
                end = date_positions.get(origin_date)
                if end is None:
                    continue
                start = end - sequence_length + 1
                if start < 0:
                    continue
                # Do not let the synthetic daily reindex in the feature panel
                # bridge a missing observation in the original city history.
                if not observed_mask[start:end + 1].all():
                    continue
                if dates[end] - dates[start] != pd.Timedelta(days=sequence_length - 1):
                    continue
                window = feature_values[start:end + 1]
                if window.shape != (sequence_length, len(feature_names)) or not np.isfinite(window).all():
                    raise ValueError(f"Invalid feature window for {city} at {origin_date.date()}")
                sequences.append(window.copy())
                labels.append(class_index[row.target])
                metadata_rows.append({config.CITY_COL: city, "origin_date": origin_date,
                                      "target_date": pd.Timestamp(row.target_date),
                                      "target": row.target})
                usable += 1
            usable_by_city[city] = usable
        X = (np.stack(sequences).astype(np.float32) if sequences
             else np.empty((0, sequence_length, len(feature_names)), dtype=np.float32))
        y = np.asarray(labels, dtype=np.int64)
        result[split_name] = SequenceSplit(X=X, y=y, metadata=pd.DataFrame(
            metadata_rows, columns=[config.CITY_COL, "origin_date", "target_date", "target"]))
        for city in config.EXPECTED_SELECTED_CITIES:
            count_rows.append({"sequence_length": sequence_length, "split": split_name,
                               "City": city, "target_examples": int(target_by_city.get(city, 0)),
                               "usable_sequences": usable_by_city[city]})
    return result, pd.DataFrame(count_rows)
