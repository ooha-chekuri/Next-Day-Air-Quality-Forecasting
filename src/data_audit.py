"""Milestone 1: audit city_day.csv against the facts recorded in the report.

Run from the project root:

    python src/data_audit.py                 # uses data/raw/ (CSV or a ZIP in it)
    python src/data_audit.py --zip path/to/Air_Quality_Data_in_India.zip

Outputs
    results/metrics/audit_report.md          human-readable report
    results/metrics/audit_summary.json       machine-readable results
    results/metrics/*.csv                    supporting tables
    results/figures/audit_*.png              charts
"""
import argparse
import json
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config  # noqa: E402
from src import data_loader  # noqa: E402

CITY, DATE, AQI, BUCKET = config.CITY_COL, config.DATE_COL, config.AQI_COL, config.BUCKET_COL


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def bucket_from_aqi(value: float) -> str | None:
    """CPCB category for a numeric AQI (used only to cross-check the file)."""
    if pd.isna(value):
        return None
    for name, upper in config.CPCB_UPPER_BOUNDS:
        if value <= upper:
            return name
    return "Severe"


def make_check(name: str, expected, actual, tolerance: float | None = None) -> dict:
    """One verification line: PASS if the actual value matches the report."""
    if tolerance is not None:
        ok = abs(float(actual) - float(expected)) <= tolerance
    else:
        ok = expected == actual
    return {
        "check": name,
        "report_says": expected,
        "found_in_file": actual,
        "status": "PASS" if ok else "FAIL",
    }


def missing_calendar_dates(df: pd.DataFrame) -> pd.DataFrame:
    """For each city: how many calendar days between first and last record
    have no row at all (this is about missing ROWS, not missing values)."""
    rows = []
    for city, g in df.groupby(CITY):
        first, last = g[DATE].min(), g[DATE].max()
        expected_days = (last - first).days + 1
        present = g[DATE].nunique()
        rows.append({
            "City": city, "first_date": first.date(), "last_date": last.date(),
            "expected_days": expected_days, "rows": len(g),
            "missing_dates": expected_days - present,
        })
    return pd.DataFrame(rows)


def city_summary(df: pd.DataFrame, selected: list[str]) -> pd.DataFrame:
    rows = []
    for city, g in df.groupby(CITY):
        rows.append({
            "City": city,
            "first_date": g[DATE].min().date(),
            "last_date": g[DATE].max().date(),
            "days": len(g),
            "AQI_missing_pct": round(g[AQI].isna().mean() * 100, 1),
            "PM2.5_missing_pct": round(g["PM2.5"].isna().mean() * 100, 1),
            "labelled_days": int(g[BUCKET].notna().sum()),
            "selected": city in selected,
        })
    return pd.DataFrame(rows).sort_values(["first_date", "City"]).reset_index(drop=True)


def select_cities(df: pd.DataFrame) -> list[str]:
    """Report rule: keep cities whose FIRST record is before the cutoff date."""
    first = df.groupby(CITY)[DATE].min()
    cutoff = pd.Timestamp(config.CITY_FIRST_RECORD_CUTOFF)
    return sorted(first[first < cutoff].index.tolist())


def label_preview(df: pd.DataFrame, cities: list[str]) -> pd.DataFrame:
    """Preview of usable examples per split, using ONLY the raw labels.

    An example (city, day t) is usable when today's category AND tomorrow's
    category are both known, and the next row really is the next calendar day.
    We count it two ways so the difference is visible:
      * by TARGET date (t+1)  <- the project specification
      * by ORIGIN date (t)    <- how the planning trial in the report did it
    """
    d = df[df[CITY].isin(cities)].sort_values([CITY, DATE]).copy()
    g = d.groupby(CITY)
    d["next_date"] = g[DATE].shift(-1)
    d["tomorrow"] = g[BUCKET].shift(-1)
    d["next_is_next_day"] = (d["next_date"] - d[DATE]).dt.days == 1
    ok = d[BUCKET].notna() & d["tomorrow"].notna() & d["next_is_next_day"]
    d = d[ok].copy()
    d["target_date"] = d[DATE] + pd.Timedelta(days=1)

    def part(dates: pd.Series) -> pd.Series:
        out = pd.Series("outside", index=dates.index)
        out[dates <= pd.Timestamp(config.TRAIN_END)] = "train"
        out[(dates >= pd.Timestamp(config.VAL_START)) & (dates <= pd.Timestamp(config.VAL_END))] = "validation"
        out[(dates >= pd.Timestamp(config.TEST_START)) & (dates <= pd.Timestamp(config.TEST_END))] = "test"
        return out

    d["split_by_target_date"] = part(d["target_date"])
    d["split_by_origin_date"] = part(d[DATE])
    rows = []
    for split in ["train", "validation", "test"]:
        rows.append({
            "split": split,
            "usable_rows_by_target_date": int((d["split_by_target_date"] == split).sum()),
            "usable_rows_by_origin_date": int((d["split_by_origin_date"] == split).sum()),
            "report_planning_trial": config.REPORT_PLANNING_TRIAL_ROWS[split],
        })
    return pd.DataFrame(rows), d


def class_share_by_period(preview_rows: pd.DataFrame) -> pd.DataFrame:
    """Class mix of TOMORROW's category in each split (by target date)."""
    d = preview_rows[preview_rows["split_by_target_date"].isin(["train", "validation", "test"])]
    tab = pd.crosstab(d["split_by_target_date"], d["tomorrow"], normalize="index") * 100
    tab = tab.reindex(index=["train", "validation", "test"], columns=config.CATEGORY_ORDER).fillna(0)
    return tab.round(1)


# ---------------------------------------------------------------------------
# The audit
# ---------------------------------------------------------------------------
def run_audit(df: pd.DataFrame, zip_info: list[dict] | None, checksum_info: dict) -> dict:
    exp = config.EXPECTED_FACTS
    sdf = data_loader.sort_city_date(df)  # sorted COPY; df is untouched

    n_rows, n_cols = df.shape
    cities_all = sorted(df[CITY].unique())
    dup = int(df.duplicated([CITY, DATE]).sum())
    gaps = missing_calendar_dates(sdf)
    total_missing_dates = int(gaps["missing_dates"].sum())
    n_missing_aqi = int(df[AQI].isna().sum())
    n_missing_bucket = int(df[BUCKET].isna().sum())
    mismatch_missing = int((df[AQI].isna() != df[BUCKET].isna()).sum())
    xylene_pct = round(df["Xylene"].isna().mean() * 100, 2)

    selected = select_cities(df)
    preview, preview_rows = label_preview(df, selected)

    checks = [
        make_check("Row count", exp["rows"], n_rows),
        make_check("Column count", exp["columns"], n_cols),
        make_check("Column names match report", config.EXPECTED_COLUMNS, list(df.columns)),
        make_check("Number of cities", exp["cities"], len(cities_all)),
        make_check("First date", exp["date_min"], str(df[DATE].min().date())),
        make_check("Last date", exp["date_max"], str(df[DATE].max().date())),
        make_check("Duplicate (City, Date) rows", exp["duplicate_city_date_rows"], dup),
        make_check("Missing calendar dates inside city histories", exp["missing_calendar_dates"], total_missing_dates),
        make_check("Rows with missing AQI", exp["missing_aqi"], n_missing_aqi),
        make_check("Rows with missing AQI_Bucket", exp["missing_aqi_bucket"], n_missing_bucket),
        make_check("Rows where only one of AQI / AQI_Bucket is missing", 0, mismatch_missing),
        make_check("Labelled rows (AQI_Bucket present)", exp["labelled_rows"], int(df[BUCKET].notna().sum())),
        make_check("Xylene missing (%)", exp["xylene_missing_pct"], xylene_pct, tolerance=0.01),
        make_check("Categories present equal the six expected",
                   sorted(config.CATEGORY_ORDER), sorted(df[BUCKET].dropna().unique())),
        make_check("City-selection rule gives 17 cities", exp["selected_city_count"], len(selected)),
        make_check("Selected cities equal the report's list",
                   sorted(config.EXPECTED_SELECTED_CITIES), selected),
    ]

    # --- tables -----------------------------------------------------------
    missing_tbl = pd.DataFrame({
        "column": df.columns,
        "missing": [int(df[c].isna().sum()) for c in df.columns],
        "missing_pct": [round(df[c].isna().mean() * 100, 2) for c in df.columns],
    })
    class_tbl = (
        df[BUCKET].value_counts().reindex(config.CATEGORY_ORDER).rename("rows").to_frame()
    )
    class_tbl["share_pct"] = (class_tbl["rows"] / class_tbl["rows"].sum() * 100).round(1)
    cities_tbl = city_summary(df, selected)
    city_missing = (
        df.groupby(CITY)[config.POLLUTANT_COLUMNS + [AQI]]
        .agg(lambda s: s.isna().mean() * 100).round(1)
    )
    per_year = df.groupby(df[DATE].dt.year)[CITY].nunique().rename("cities_with_data").to_frame()
    class_by_period = class_share_by_period(preview_rows)

    # --- unexpected findings ---------------------------------------------
    findings = []
    above_500 = df[df[AQI] > 500]
    if len(above_500):
        findings.append({
            "issue": "AQI values above 500 (CPCB scale stops at 500)",
            "detail": (f"{len(above_500)} rows, max {df[AQI].max():.0f}; "
                       f"labels: {above_500[BUCKET].value_counts().to_dict()}; "
                       f"top cities: {above_500[CITY].value_counts().head(3).to_dict()}"),
            "action": "Keep (decision in report: they stay Severe).",
        })
    expected_bucket = df[AQI].map(bucket_from_aqi)
    both = df[AQI].notna() & df[BUCKET].notna()
    n_bad = int((expected_bucket[both] != df.loc[both, BUCKET]).sum())
    findings.append({
        "issue": "AQI_Bucket versus AQI ranges",
        "detail": f"{n_bad} rows where the label disagrees with the CPCB range for that AQI",
        "action": "None needed." if n_bad == 0 else "Investigate before using labels.",
    })
    neg = int((df[config.POLLUTANT_COLUMNS + [AQI]] < 0).sum().sum())
    findings.append({
        "issue": "Negative pollutant or AQI values",
        "detail": f"{neg} values",
        "action": "None needed." if neg == 0 else "Investigate.",
    })
    for col, limit in [("PM2.5", 900), ("PM10", 900)]:
        n = int((df[col] > limit).sum())
        if n:
            findings.append({
                "issue": f"Very large {col} readings (> {limit})",
                "detail": f"{n} rows, max {df[col].max():.0f}",
                "action": "Keep (real extreme days or sensor errors cannot be told apart).",
            })
    short = cities_tbl[cities_tbl["days"] < 1000]
    findings.append({
        "issue": "Cities with fewer than 1,000 days",
        "detail": f"{len(short)} of {len(cities_all)}: {short['City'].tolist()}",
        "action": "Excluded or limited by the 17-city rule where they start after 2017.",
    })
    heavy = cities_tbl[cities_tbl["AQI_missing_pct"] >= 30]
    findings.append({
        "issue": "Selected cities with 30%+ of AQI missing",
        "detail": str(heavy[heavy["selected"]][["City", "AQI_missing_pct"]].values.tolist()),
        "action": "Kept by the rule; they simply contribute fewer labelled examples.",
    })
    whitespace = int((df[CITY] != df[CITY].str.strip()).sum())
    findings.append({
        "issue": "City names with stray whitespace",
        "detail": f"{whitespace} rows",
        "action": "None needed." if whitespace == 0 else "Strip before grouping.",
    })
    pv = preview.set_index("split")
    deltas = {k: int(pv.loc[k, "usable_rows_by_target_date"] - pv.loc[k, "report_planning_trial"])
              for k in ["train", "validation", "test"]}
    findings.append({
        "issue": "Split row counts differ slightly from report section 5.5",
        "detail": ("The report's counts came from the planning trial, which split by ORIGIN date "
                   "(and those numbers are reproduced exactly by the origin-date column). "
                   "The specification splits by TARGET date. Difference vs report: "
                   f"{deltas}."),
        "action": "Expected: boundary days move between splits. Needs your OK.",
    })

    summary = {
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "raw_file": {"path": str(config.CITY_DAY_PATH), **checksum_info},
        "zip_contents": zip_info,
        "checks": checks,
        "n_pass": sum(c["status"] == "PASS" for c in checks),
        "n_fail": sum(c["status"] == "FAIL" for c in checks),
        "selected_cities": selected,
        "findings": findings,
    }
    tables = {
        "missing_by_column": missing_tbl,
        "class_distribution": class_tbl.reset_index(names="category"),
        "city_summary": cities_tbl,
        "city_missing_pct": city_missing.reset_index(),
        "calendar_gaps_by_city": gaps,
        "cities_per_year": per_year.reset_index(names="year"),
        "label_preview_by_split": preview,
        "class_share_by_split_target_date": class_by_period.reset_index(names="split"),
    }
    return {"summary": summary, "tables": tables, "df_sorted": sdf, "above_500": above_500}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def make_figures(result: dict, out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t, df = result["tables"], result["df_sorted"]
    selected = result["summary"]["selected_cities"]
    saved = []

    def save(fig, name):
        path = out_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        saved.append(name)

    # 1. missing values per column
    m = t["missing_by_column"].sort_values("missing_pct")
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#c0392b" if c == "Xylene" else "#4c72b0" for c in m["column"]]
    ax.barh(m["column"], m["missing_pct"], color=colors)
    ax.set_xlabel("Missing (%) over all 29,531 rows")
    ax.set_title("Missing values by column")
    save(fig, "audit_missing_by_column.png")

    # 2. class distribution
    c = t["class_distribution"]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(c["category"], c["rows"], color="#4c72b0")
    for bar, pct in zip(bars, c["share_pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{pct}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Labelled rows")
    ax.set_title("AQI category distribution (all cities, labelled rows only)")
    save(fig, "audit_class_distribution.png")

    # 3. city history timeline
    cs = t["city_summary"].copy()
    cs["first"], cs["last"] = pd.to_datetime(cs["first_date"]), pd.to_datetime(cs["last_date"])
    cs = cs.sort_values("first", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, r in cs.iterrows():
        ax.barh(i, (r["last"] - r["first"]).days, left=r["first"],
                color="#2e8b57" if r["selected"] else "#bbbbbb")
    ax.set_yticks(range(len(cs)))
    ax.set_yticklabels(cs["City"])
    for label, date in [("train end", config.TRAIN_END), ("validation end", config.VAL_END)]:
        ax.axvline(pd.Timestamp(date), color="black", ls="--", lw=1)
        ax.text(pd.Timestamp(date), len(cs), label, rotation=90, va="bottom", fontsize=8)
    ax.axvline(pd.Timestamp(config.CITY_FIRST_RECORD_CUTOFF), color="#c0392b", ls=":", lw=1.5)
    ax.set_title("Data history per city (green = selected: first record before 2018-01-01)", pad=40, fontsize=10)
    save(fig, "audit_city_history.png")

    # 4. cities per year
    y = t["cities_per_year"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(y["year"].astype(str), y["cities_with_data"], color="#4c72b0")
    ax.set_ylabel("Cities with data")
    ax.set_title("More cities join every year")
    save(fig, "audit_cities_per_year.png")

    # 5. missing heatmap city x column
    cm = t["city_missing_pct"].set_index("City")
    cm = cm.loc[[c for c in cs.sort_values("first")["City"]]]
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(cm, annot=True, fmt=".0f", cmap="Reds", cbar_kws={"label": "% missing"}, ax=ax, annot_kws={"size": 7})
    ax.set_title("Missing values (%) by city and column (cities ordered by first record)")
    save(fig, "audit_missing_heatmap_city_column.png")

    # 6. AQI over time for four cities (display clipped at 600)
    sample = [c for c in ["Delhi", "Ahmedabad", "Mumbai", "Chennai"] if c in set(df[CITY])]
    fig, axes = plt.subplots(len(sample), 1, figsize=(10, 2.4 * len(sample)), sharex=True)
    for ax, city in zip(np.atleast_1d(axes), sample):
        g = df[df[CITY] == city]
        ax.plot(g[DATE], g[AQI].clip(upper=600), lw=0.7)
        ax.set_ylabel(city)
        ax.axhline(400, color="#c0392b", lw=0.6, ls="--")
    np.atleast_1d(axes)[0].set_title("Daily AQI (display clipped at 600; dashed line = Severe threshold 400)")
    save(fig, "audit_aqi_timeseries_sample.png")

    # 7. AQI above 500 by city
    a5 = result["above_500"][CITY].value_counts()
    if len(a5):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(a5.index, a5.values, color="#c0392b")
        ax.set_ylabel("Rows with AQI > 500")
        ax.set_title("Where the AQI > 500 rows come from")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        save(fig, "audit_aqi_above_500_by_city.png")

    # 8. class mix by split (selected cities, by target date)
    cb = t["class_share_by_split_target_date"].set_index("split")
    fig, ax = plt.subplots(figsize=(8, 4))
    cb.plot(kind="barh", stacked=True, ax=ax, colormap="RdYlGn_r")
    ax.set_xlabel("Share of tomorrow's category (%)")
    ax.set_title("Class mix changes over time (selected cities, split by target date)")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    save(fig, "audit_class_mix_by_split.png")
    return saved


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.tolist()) + " |")
    return "\n".join(lines)


def write_report(result: dict, figures: list[str], path: Path) -> None:
    s, t = result["summary"], result["tables"]
    out = ["# Milestone 1: Data audit report", ""]
    out += [f"Environment: Python {s['environment']['python']}, pandas {s['environment']['pandas']}, "
            f"numpy {s['environment']['numpy']}", ""]
    out += ["## 1. Raw file", "",
            f"- File: `{s['raw_file']['path']}`",
            f"- SHA-256: `{s['raw_file']['sha256']}` ({s['raw_file']['status']})", ""]
    if s["zip_contents"]:
        out += ["ZIP contents:", ""]
        out += [f"- {z['name']} ({z['size_bytes']:,} bytes)" for z in s["zip_contents"]] + [""]
    out += ["## 2. Checks against the report", "",
            f"**{s['n_pass']} passed, {s['n_fail']} failed.**", ""]
    chk = pd.DataFrame(s["checks"])
    chk["report_says"] = chk["report_says"].astype(str).str.slice(0, 60)
    chk["found_in_file"] = chk["found_in_file"].astype(str).str.slice(0, 60)
    out += [df_to_md(chk), ""]
    out += ["## 3. Missing values by column", "", df_to_md(t["missing_by_column"]), ""]
    out += ["## 4. AQI category distribution (labelled rows)", "", df_to_md(t["class_distribution"]), ""]
    out += ["## 5. Cities", "",
            "`selected` = first record before " + config.CITY_FIRST_RECORD_CUTOFF + ".", "",
            df_to_md(t["city_summary"]), ""]
    out += [f"Selected cities ({len(s['selected_cities'])}): {', '.join(s['selected_cities'])}", ""]
    out += ["## 6. Usable examples per split (raw-label preview)", "",
            "An example is usable when today's and tomorrow's categories are both known and the "
            "next row is the next calendar day. This preview needs no cleaning, so it can be "
            "compared directly with the report.", "",
            df_to_md(t["label_preview_by_split"]), "",
            "Class mix of tomorrow's category per split (%, split by target date):", "",
            df_to_md(t["class_share_by_split_target_date"]), ""]
    out += ["## 7. Unexpected findings and notes", "",
            df_to_md(pd.DataFrame(s["findings"])), ""]
    out += ["## 8. Figures", ""] + [f"- `results/figures/{f}`" for f in figures] + [""]
    path.write_text("\n".join(out), encoding="utf-8")


# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Audit city_day.csv (Milestone 1).")
    parser.add_argument("--zip", type=Path, default=None, help="Path to the Kaggle ZIP.")
    args = parser.parse_args(argv)

    zip_info = None
    if args.zip is not None:
        zip_info = data_loader.inspect_zip(args.zip)
        missing_members = [m for m in config.EXPECTED_ZIP_MEMBERS
                           if m not in {Path(z["name"]).name for z in zip_info}]
        if missing_members:
            print(f"WARNING: ZIP is missing expected files: {missing_members}")
    csv_path = data_loader.find_city_day_csv(zip_path=args.zip)
    checksum = data_loader.record_or_check_checksum(csv_path)
    df = data_loader.load_city_day(csv_path)

    result = run_audit(df, zip_info, checksum)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in result["tables"].items():
        table.to_csv(config.METRICS_DIR / f"audit_{name}.csv", index=False)
    figures = make_figures(result, config.FIGURES_DIR)
    (config.METRICS_DIR / "audit_summary.json").write_text(
        json.dumps(result["summary"], indent=2, default=str), encoding="utf-8")
    write_report(result, figures, config.METRICS_DIR / "audit_report.md")

    s = result["summary"]
    print(f"Audit finished: {s['n_pass']} checks passed, {s['n_fail']} failed.")
    for c in s["checks"]:
        if c["status"] == "FAIL":
            print(f"  FAIL: {c['check']} (report: {c['report_says']}, file: {c['found_in_file']})")
    print(f"Report: {config.METRICS_DIR / 'audit_report.md'}")
    return 0 if s["n_fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
