"""Finding, extracting and loading city_day.csv.

The raw file is NEVER modified. If it is already in data/raw/ it is only
read; if it has to be extracted from the Kaggle ZIP, it is copied out
byte-for-byte and its SHA-256 checksum is stored next to it, so any later
change is detected.
"""
import hashlib
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config  # noqa: E402


class DataFileError(RuntimeError):
    """Raised when the dataset cannot be found or does not look right."""


def sha256_of_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_zip(zip_path: Path) -> list[dict]:
    """List what is inside the ZIP (name, size) without extracting anything."""
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise DataFileError(f"ZIP file not found: {zip_path}")
    try:
        with zipfile.ZipFile(zip_path) as archive:
            return [
                {"name": info.filename, "size_bytes": info.file_size}
                for info in archive.infolist()
                if not info.is_dir()
            ]
    except zipfile.BadZipFile as exc:
        raise DataFileError(f"{zip_path} is not a valid ZIP file") from exc


def extract_city_day(zip_path: Path, raw_dir: Path = config.DATA_RAW) -> Path:
    """Copy city_day.csv out of the ZIP into data/raw/ (only that one file).

    If a file with that name already exists, it is left untouched; we only
    check that it matches the one inside the ZIP.
    """
    zip_path, raw_dir = Path(zip_path), Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / config.CITY_DAY_FILENAME
    try:
        with zipfile.ZipFile(zip_path) as archive:
            members = [
                n for n in archive.namelist()
                if Path(n).name.lower() == config.CITY_DAY_FILENAME
            ]
            if not members:
                raise DataFileError(
                    f"{config.CITY_DAY_FILENAME} not found inside {zip_path}. "
                    f"Contents: {archive.namelist()}"
                )
            data = archive.read(members[0])
    except zipfile.BadZipFile as exc:
        raise DataFileError(f"{zip_path} is not a valid ZIP file") from exc

    zip_hash = hashlib.sha256(data).hexdigest()
    if target.exists():
        if sha256_of_file(target) != zip_hash:
            raise DataFileError(
                f"{target} already exists but differs from the file in the ZIP. "
                "Not overwriting. Move or delete it yourself if that is intended."
            )
    else:
        target.write_bytes(data)
    return target


def find_city_day_csv(raw_dir: Path = config.DATA_RAW, zip_path: Path | None = None) -> Path:
    """Return the path to city_day.csv, extracting it from a ZIP if needed."""
    raw_dir = Path(raw_dir)
    if zip_path is not None:
        return extract_city_day(Path(zip_path), raw_dir)
    csv_path = raw_dir / config.CITY_DAY_FILENAME
    if csv_path.exists():
        return csv_path
    zips = sorted(raw_dir.glob("*.zip"))
    if zips:
        return extract_city_day(zips[0], raw_dir)
    raise DataFileError(
        f"Could not find {config.CITY_DAY_FILENAME}.\n"
        f"Put the Kaggle ZIP (or the CSV itself) in {raw_dir}, "
        "or pass --zip /path/to/file.zip"
    )


def record_or_check_checksum(csv_path: Path) -> dict:
    """Store the checksum the first time; verify it on later runs."""
    csv_path = Path(csv_path)
    current = sha256_of_file(csv_path)
    sha_path = csv_path.parent / (csv_path.name + ".sha256")
    if not sha_path.exists():
        sha_path.write_text(current + "\n")
        return {"sha256": current, "status": "recorded (first run)"}
    saved = sha_path.read_text().split()[0]
    status = "unchanged" if saved == current else "CHANGED since first run"
    return {"sha256": current, "status": status, "saved_sha256": saved}


def load_city_day(csv_path: Path | None = None) -> pd.DataFrame:
    """Read city_day.csv exactly as published (no cleaning, no sorting)."""
    csv_path = Path(csv_path) if csv_path else config.CITY_DAY_PATH
    if not csv_path.exists():
        raise DataFileError(f"File not found: {csv_path}")
    try:
        df = pd.read_csv(csv_path, parse_dates=[config.DATE_COL])
    except Exception as exc:  # pandas raises several different errors
        raise DataFileError(f"Could not read {csv_path}: {exc}") from exc
    missing = [c for c in config.EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise DataFileError(f"Missing expected columns: {missing}")
    if df[config.DATE_COL].isna().any():
        raise DataFileError("Some Date values could not be parsed.")
    return df


def sort_city_date(df: pd.DataFrame) -> pd.DataFrame:
    """Return a COPY sorted by City then Date (the original is untouched)."""
    return df.sort_values([config.CITY_COL, config.DATE_COL]).reset_index(drop=True)
