"""Persistence baseline aligned to current-day raw AQI categories."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config  # noqa: E402


def align_current_categories(processed: pd.DataFrame, raw: pd.DataFrame) -> pd.Series:
    """Recover origin-day AQI_Bucket by (City, Date) for each processed row.

    The returned category is metadata for persistence only and must never be
    appended to the model feature matrix.
    """
    key = [config.CITY_COL, config.DATE_COL]
    required_processed = {*key, "target_date", "target"}
    required_raw = {*key, config.BUCKET_COL}
    if required_processed - set(processed.columns):
        raise ValueError(f"Processed rows lack columns: {sorted(required_processed - set(processed.columns))}")
    if required_raw - set(raw.columns):
        raise ValueError(f"Raw rows lack columns: {sorted(required_raw - set(raw.columns))}")
    left = processed[key + ["target_date", "target"]].copy()
    right = raw[key + [config.BUCKET_COL]].copy()
    left[config.DATE_COL] = pd.to_datetime(left[config.DATE_COL])
    left["target_date"] = pd.to_datetime(left["target_date"])
    right[config.DATE_COL] = pd.to_datetime(right[config.DATE_COL])
    if right.duplicated(key).any():
        raise ValueError("Raw data has duplicate city/date keys")
    if not (left["target_date"] == left[config.DATE_COL] + pd.Timedelta(days=1)).all():
        raise ValueError("Processed targets are not aligned to the next calendar day")
    aligned = left.merge(right, on=key, how="left", validate="one_to_one", indicator=True)
    if not aligned["_merge"].eq("both").all() or aligned[config.BUCKET_COL].isna().any():
        raise ValueError("Could not recover current-day category for every processed row")
    valid = aligned[config.BUCKET_COL].isin(config.CATEGORY_ORDER)
    if not valid.all():
        raise ValueError("Current-day raw category contains an unknown label")
    # Protect the pairing: the processed next-day target must equal raw label
    # at target_date, independently verified for this alignment operation.
    next_labels = raw[key + [config.BUCKET_COL]].copy()
    next_labels[config.DATE_COL] = pd.to_datetime(next_labels[config.DATE_COL])
    next_labels = next_labels.rename(columns={config.DATE_COL: "target_date", config.BUCKET_COL: "_raw_target"})
    checked = aligned.merge(next_labels, on=[config.CITY_COL, "target_date"], how="left", validate="one_to_one")
    if checked["_raw_target"].isna().any() or not checked["target"].eq(checked["_raw_target"]).all():
        raise ValueError("Processed target does not match raw AQI_Bucket on target_date")
    return pd.Series(aligned[config.BUCKET_COL].to_numpy(), index=processed.index, name="prediction")
