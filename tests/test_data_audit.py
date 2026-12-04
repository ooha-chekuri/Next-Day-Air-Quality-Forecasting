"""Basic tests for Milestone 1 (selection rule, gaps, loader, split preview)."""
import zipfile

import pandas as pd
import pytest

from configs import config
from src import data_audit, data_loader


def make_df(rows):
    """rows: list of (city, 'YYYY-MM-DD', bucket)"""
    df = pd.DataFrame(rows, columns=["City", "Date", "AQI_Bucket"])
    df["Date"] = pd.to_datetime(df["Date"])
    df["AQI"] = df["AQI_Bucket"].map({"Good": 40, "Moderate": 150, "Severe": 450})
    return df


def test_bucket_from_aqi_boundaries():
    assert data_audit.bucket_from_aqi(50) == "Good"
    assert data_audit.bucket_from_aqi(51) == "Satisfactory"
    assert data_audit.bucket_from_aqi(400) == "Very Poor"
    assert data_audit.bucket_from_aqi(401) == "Severe"
    assert data_audit.bucket_from_aqi(2049) == "Severe"
    assert data_audit.bucket_from_aqi(float("nan")) is None


def test_make_check_pass_and_fail():
    assert data_audit.make_check("x", 5, 5)["status"] == "PASS"
    assert data_audit.make_check("x", 5, 6)["status"] == "FAIL"
    assert data_audit.make_check("x", 61.32, 61.325, tolerance=0.01)["status"] == "PASS"


def test_city_selection_rule_uses_first_record_before_cutoff():
    df = make_df([
        ("Early", "2017-12-31", "Good"), ("Early", "2018-01-01", "Good"),
        ("Boundary", "2018-01-01", "Good"),   # exactly the cutoff -> NOT selected
        ("Late", "2019-05-01", "Good"),
    ])
    assert data_audit.select_cities(df) == ["Early"]


def test_missing_calendar_dates_detects_a_gap():
    df = make_df([("A", "2020-01-01", "Good"), ("A", "2020-01-02", "Good"),
                  ("A", "2020-01-05", "Good")])
    gaps = data_audit.missing_calendar_dates(df)
    assert int(gaps.loc[0, "missing_dates"]) == 2  # Jan 3 and Jan 4


def test_label_preview_target_date_and_city_boundaries():
    # City A: consecutive days across the train/validation boundary.
    # City B directly follows A in the table; B must never be paired with A's rows.
    df = make_df([
        ("A", "2018-12-30", "Good"), ("A", "2018-12-31", "Moderate"), ("A", "2019-01-01", "Severe"),
        ("B", "2019-01-01", "Good"), ("B", "2019-01-02", "Good"),
    ])
    preview, rows = data_audit.label_preview(df, ["A", "B"])
    # Usable pairs: A:12-30->12-31, A:12-31->01-01, B:01-01->01-02  (3 rows)
    assert len(rows) == 3
    # A:12-31 -> 01-01 has target 2019-01-01 => validation by target date, train by origin date
    row = rows[(rows["City"] == "A") & (rows["Date"] == pd.Timestamp("2018-12-31"))].iloc[0]
    assert row["split_by_target_date"] == "validation"
    assert row["split_by_origin_date"] == "train"
    # the target is really the NEXT day's category of the SAME city
    assert row["tomorrow"] == "Severe"


def test_label_preview_skips_rows_when_next_row_is_not_next_day():
    df = make_df([("A", "2020-01-01", "Good"), ("A", "2020-01-03", "Good")])
    _, rows = data_audit.label_preview(df, ["A"])
    assert len(rows) == 0


def test_label_preview_skips_missing_labels():
    df = make_df([("A", "2020-01-01", "Good"), ("A", "2020-01-02", None), ("A", "2020-01-03", "Good")])
    _, rows = data_audit.label_preview(df, ["A"])
    assert len(rows) == 0


# ---------------------------- loader -------------------------------------
def write_zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)


def test_find_city_day_csv_raises_helpful_error_when_nothing_present(tmp_path):
    with pytest.raises(data_loader.DataFileError, match="Could not find"):
        data_loader.find_city_day_csv(raw_dir=tmp_path)


def test_extract_and_refuse_to_overwrite_changed_file(tmp_path):
    zip_path = tmp_path / "a.zip"
    write_zip(zip_path, {"city_day.csv": "City,Date\nA,2020-01-01\n"})
    raw = tmp_path / "raw"
    out = data_loader.extract_city_day(zip_path, raw)
    assert out.read_text() == "City,Date\nA,2020-01-01\n"
    # extracting again with identical content is fine
    data_loader.extract_city_day(zip_path, raw)
    # a different file already present must not be overwritten
    out.write_text("changed")
    with pytest.raises(data_loader.DataFileError, match="differs"):
        data_loader.extract_city_day(zip_path, raw)
    assert out.read_text() == "changed"


def test_checksum_records_then_detects_change(tmp_path):
    f = tmp_path / "city_day.csv"
    f.write_text("abc")
    assert "recorded" in data_loader.record_or_check_checksum(f)["status"]
    assert data_loader.record_or_check_checksum(f)["status"] == "unchanged"
    f.write_text("abcd")
    assert "CHANGED" in data_loader.record_or_check_checksum(f)["status"]


def test_load_city_day_reports_missing_columns(tmp_path):
    f = tmp_path / "city_day.csv"
    f.write_text("City,Date\nA,2020-01-01\n")
    with pytest.raises(data_loader.DataFileError, match="Missing expected columns"):
        data_loader.load_city_day(f)


def test_zip_without_city_day_gives_clear_error(tmp_path):
    zip_path = tmp_path / "a.zip"
    write_zip(zip_path, {"other.csv": "x"})
    with pytest.raises(data_loader.DataFileError, match="not found inside"):
        data_loader.extract_city_day(zip_path, tmp_path / "raw")


def test_real_file_checks_if_present():
    """If the real dataset is in data/raw, the report's facts must hold."""
    if not config.CITY_DAY_PATH.exists():
        pytest.skip("data/raw/city_day.csv not present")
    df = data_loader.load_city_day()
    assert df.shape == (config.EXPECTED_FACTS["rows"], config.EXPECTED_FACTS["columns"])
    assert sorted(data_audit.select_cities(df)) == sorted(config.EXPECTED_SELECTED_CITIES)
