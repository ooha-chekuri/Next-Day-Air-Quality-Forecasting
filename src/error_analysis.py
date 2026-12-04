"""City, period, and category error analysis from saved model predictions.

This module deliberately consumes prediction CSVs only; it never loads models
or trains/tunes them. Test-set analysis is the primary comparison.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config  # noqa: E402

MODEL_FILES = {
    "persistence": "persistence_{split}_predictions.csv",
    "random_forest": "random_forest_{split}_predictions.csv",
    "xgboost": "xgboost_{split}_predictions.csv",
    "tcn_30d": "tcn_30d_{split}_predictions.csv",
    "tcn_60d": "tcn_60d_{split}_predictions.csv",
}
KEYS = ["City", "target_date"]
PERIODS = {
    "pre_lockdown": ("2020-01-01", "2020-02-29"),
    "transition": ("2020-03-01", "2020-03-24"),
    "lockdown": ("2020-03-25", "2020-05-31"),
    "post_lockdown": ("2020-06-01", "2020-07-01"),
}


def normalize_predictions(frame: pd.DataFrame, model: str, split: str) -> pd.DataFrame:
    """Normalize either tabular ML or TCN prediction column conventions."""
    actual_col = "target" if "target" in frame else "actual"
    predicted_col = "prediction" if "prediction" in frame else "predicted"
    origin_col = "Date" if "Date" in frame else "origin_date"
    required = {"City", "target_date", actual_col, predicted_col, origin_col}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{model}/{split} is missing columns: {sorted(missing)}")
    out = frame[["City", origin_col, "target_date", actual_col, predicted_col]].copy()
    out.columns = ["City", "origin_date", "target_date", "actual", "predicted"]
    out["model"] = model
    out["split"] = split
    for col in ("origin_date", "target_date"):
        out[col] = pd.to_datetime(out[col], errors="coerce").dt.strftime("%Y-%m-%d")
    return out


def load_prediction_files(prediction_dir: Path, splits=("train", "validation", "test")):
    """Load and validate all available saved predictions and coverage."""
    normalized, coverage = {}, []
    for model, template in MODEL_FILES.items():
        for split in splits:
            path = Path(prediction_dir) / template.format(split=split)
            if not path.exists():
                coverage.append({"model": model, "split": split, "file": path.name,
                                 "file_exists": False, "rows": 0, "duplicate_keys": 0,
                                 "missing_actual": 0, "missing_prediction": 0})
                continue
            frame = normalize_predictions(pd.read_csv(path), model, split)
            dups = int(frame.duplicated(KEYS, keep=False).sum())
            origin = pd.to_datetime(frame.origin_date, errors="coerce")
            target = pd.to_datetime(frame.target_date, errors="coerce")
            misaligned = int(((target - origin).dt.days != 1).sum())
            coverage.append({"model": model, "split": split, "file": path.name,
                             "file_exists": True, "rows": len(frame),
                             "duplicate_keys": dups,
                             "origin_target_not_next_day": misaligned,
                             "missing_actual": int(frame.actual.isna().sum()),
                             "missing_prediction": int(frame.predicted.isna().sum()),
                             "origin_min": frame.origin_date.min(), "origin_max": frame.origin_date.max(),
                             "target_min": frame.target_date.min(), "target_max": frame.target_date.max()})
            if dups:
                raise ValueError(f"Duplicate City/target_date records in {path.name}: {dups}")
            normalized[(model, split)] = frame
    return normalized, pd.DataFrame(coverage)


def common_rows(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Return each frame restricted to keys complete across all given models."""
    keysets = [set(map(tuple, f[KEYS].itertuples(index=False, name=None))) for f in frames.values()]
    common = set.intersection(*keysets) if keysets else set()
    result = {}
    for name, frame in frames.items():
        out = frame[frame[KEYS].apply(tuple, axis=1).isin(common)].copy()
        result[name] = out
    return result


def metric_values(actual, predicted) -> dict:
    """Calculate fixed-order aggregate and per-class classification metrics."""
    pairs = pd.DataFrame({"actual": actual, "predicted": predicted}).dropna()
    y, p = pairs.actual.tolist(), pairs.predicted.tolist()
    classes = list(config.CATEGORY_ORDER)
    unknown = (set(y) | set(p)) - set(classes)
    if unknown:
        raise ValueError(f"Unknown categories: {sorted(unknown)}")
    pos = {c: i for i, c in enumerate(classes)}
    precision, recall, f1, support = precision_recall_fscore_support(
        y, p, labels=classes, zero_division=0)
    return {
        "n": len(y), "accuracy": float(accuracy_score(y, p)) if y else float("nan"),
        "macro_f1": float(f1_score(y, p, labels=classes, average="macro", zero_division=0)) if y else float("nan"),
        "weighted_f1": float(f1_score(y, p, labels=classes, average="weighted", zero_division=0)) if y else float("nan"),
        "within_one_category_accuracy": float(np.mean([abs(pos[a] - pos[b]) <= 1 for a, b in zip(y, p)])) if y else float("nan"),
        "per_category": {c: {"precision": float(precision[i]), "recall": float(recall[i]),
                             "f1": float(f1[i]), "support": int(support[i])} for i, c in enumerate(classes)},
        "confusion_matrix": confusion_matrix(y, p, labels=classes).tolist(),
    }


def period_for(target_date) -> str:
    """Assign the target date to a reported 2020 test period."""
    date = pd.Timestamp(target_date).normalize()
    for name, (start, end) in PERIODS.items():
        if pd.Timestamp(start) <= date <= pd.Timestamp(end):
            return name
    return "outside_test_periods"


def analyze(prediction_dir: Path, analysis_dir: Path, figures_dir: Path) -> dict:
    """Create Milestone 5A tables, report, and plots from existing CSVs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    analysis_dir, figures_dir = Path(analysis_dir), Path(figures_dir)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    loaded, coverage = load_prediction_files(prediction_dir)
    coverage.to_json(analysis_dir / "prediction_coverage_report.json", orient="records", indent=2)
    test = {m: f for (m, s), f in loaded.items() if s == "test"}
    valid_test = {m: f.dropna(subset=["actual", "predicted"]).copy() for m, f in test.items()}
    common = common_rows(valid_test)
    all_keys = set().union(*(set(map(tuple, f[KEYS].itertuples(index=False, name=None)))
                             for f in valid_test.values())) if valid_test else set()
    missing_key_rows = []
    for model, frame in valid_test.items():
        keys = set(map(tuple, frame[KEYS].itertuples(index=False, name=None)))
        for city, target_date in sorted(all_keys - keys):
            missing_key_rows.append({"model": model, "City": city, "target_date": target_date,
                                     "reason": "prediction row absent or actual/prediction missing"})
    pd.DataFrame(missing_key_rows, columns=["model", "City", "target_date", "reason"]).to_csv(
        analysis_dir / "missing_comparison_rows.csv", index=False)
    # Validate labels match on shared city/date keys, then use common rows for fair comparisons.
    if common:
        actual_maps = [f.set_index(KEYS).actual for f in common.values()]
        reference = actual_maps[0]
        for values in actual_maps[1:]:
            aligned = values.reindex(reference.index)
            if not reference.equals(aligned):
                raise ValueError("Actual labels disagree across models on common evaluation rows")
    fair = common

    # Coverage and common-row counts per model.
    coverage["valid_rows"] = coverage.apply(lambda r: len(valid_test.get(r.model, [])) if r.split == "test" else np.nan, axis=1)
    coverage["common_test_rows"] = coverage.apply(lambda r: len(next(iter(common.values()))) if r.split == "test" and common else np.nan, axis=1)
    coverage["missing_from_common_key_union"] = coverage.apply(
        lambda r: len(all_keys - set(map(tuple, valid_test[r.model][KEYS].itertuples(index=False, name=None))))
        if r.split == "test" and r.model in valid_test else np.nan, axis=1)
    coverage.to_json(analysis_dir / "prediction_coverage_report.json", orient="records", indent=2)

    category_rows, confusion_rows, city_rows, period_rows, dist_rows, error_rows = [], [], [], [], [], []
    for model, frame in fair.items():
        metrics = metric_values(frame.actual, frame.predicted)
        for category, scores in metrics["per_category"].items():
            category_rows.append({"model": model, "category": category, **scores})
        mat = np.asarray(metrics["confusion_matrix"])
        pairs = []
        for i in range(len(config.CATEGORY_ORDER)):
            for j in range(len(config.CATEGORY_ORDER)):
                if i != j and mat[i, j] > 0:
                    pairs.append((int(mat[i, j]), config.CATEGORY_ORDER[i], config.CATEGORY_ORDER[j]))
        confusion_rows.extend({"model": model, "actual_category": a, "predicted_category": p, "count": n}
                              for n, a, p in sorted(pairs, reverse=True))
        fig, ax = plt.subplots(figsize=(7.2, 5.8))
        sns.heatmap(mat, annot=True, fmt="d", cmap="Blues", xticklabels=config.CATEGORY_ORDER,
                    yticklabels=config.CATEGORY_ORDER, ax=ax)
        ax.set(xlabel="Predicted", ylabel="Actual", title=f"{model}: test confusion matrix")
        fig.tight_layout(); fig.savefig(figures_dir / f"confusion_{model}_test_analysis.png", dpi=160); plt.close(fig)
        for city, group in frame.groupby("City", sort=True):
            m = metric_values(group.actual, group.predicted)
            city_rows.append({"city": city, "model": model, "n": m["n"], "accuracy": m["accuracy"],
                              "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
                              "within_one_category_accuracy": m["within_one_category_accuracy"]})
        data = frame.assign(period=frame.target_date.map(period_for))
        for period, group in data.groupby("period", sort=False):
            if period == "outside_test_periods":
                continue
            m = metric_values(group.actual, group.predicted)
            period_rows.append({"period": period, "model": model, "n": m["n"], "accuracy": m["accuracy"],
                                "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
                                "within_one_category_accuracy": m["within_one_category_accuracy"]})
            for cat, scores in m["per_category"].items():
                dist_rows.append({"period": period, "model": model, "category": cat, **scores})
        wrong = frame[frame.actual != frame.predicted].copy()
        positions = {c: i for i, c in enumerate(config.CATEGORY_ORDER)}
        for row in wrong.itertuples(index=False):
            error_rows.append({"City": row.City, "origin_date": row.origin_date, "target_date": row.target_date,
                               "actual": row.actual, "predicted": row.predicted, "model": model,
                               "category_distance": abs(positions[row.actual] - positions[row.predicted])})

    city_df = pd.DataFrame(city_rows)
    city_df.to_csv(analysis_dir / "city_wise_metrics.csv", index=False)
    city_df.pivot(index="city", columns="model", values="macro_f1").to_csv(analysis_dir / "city_wise_model_comparison.csv")
    category_df = pd.DataFrame(category_rows)
    category_df.to_csv(analysis_dir / "category_error_analysis.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(analysis_dir / "confused_category_pairs.csv", index=False)
    period_df = pd.DataFrame(period_rows)
    period_df.to_csv(analysis_dir / "period_wise_metrics.csv", index=False)
    dist_df = pd.DataFrame(dist_rows)
    # Actual category support is model-independent; retain one copy per period.
    if not dist_df.empty:
        dist_df[dist_df.model == next(iter(fair))][["period", "category", "support"]].to_csv(
            analysis_dir / "period_category_distribution.csv", index=False)
    errors = pd.DataFrame(error_rows)
    if not errors.empty:
        errors = errors.sort_values(["category_distance", "model", "City", "target_date"], ascending=[False, True, True, True])
    errors.to_csv(analysis_dir / "representative_errors.csv", index=False)

    if not city_df.empty:
        pivot = city_df.pivot(index="city", columns="model", values="macro_f1")
        ax = pivot.plot(kind="bar", figsize=(15, 7))
        ax.set_ylabel("Macro-F1"); ax.set_xlabel("City"); ax.set_title("Test macro-F1 by city and model")
        ax.legend(title="Model", ncol=3); plt.xticks(rotation=45, ha="right"); plt.tight_layout()
        plt.savefig(figures_dir / "city_wise_macro_f1.png", dpi=160); plt.close()
    if not period_df.empty:
        for metric, filename, title in [("macro_f1", "period_wise_macro_f1.png", "Macro-F1 by 2020 period"),
                                        ("accuracy", "period_wise_accuracy.png", "Accuracy by 2020 period")]:
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.barplot(data=period_df, x="period", y=metric, hue="model", ax=ax)
            ax.set_title(title); fig.tight_layout(); fig.savefig(figures_dir / filename, dpi=160); plt.close(fig)
    if not dist_df.empty:
        actual_dist = dist_df[dist_df.model == next(iter(fair))]
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=actual_dist, x="period", y="support", hue="category", hue_order=config.CATEGORY_ORDER, ax=ax)
        ax.set_title("Actual AQI category distribution by period"); fig.tight_layout()
        fig.savefig(figures_dir / "period_category_distribution.png", dpi=160); plt.close(fig)
    if not category_df.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=category_df, x="category", y="recall", hue="model", hue_order=list(fair),
                    order=config.CATEGORY_ORDER, ax=ax)
        ax.set_ylim(0, 1); ax.set_title("Test recall by AQI category"); plt.xticks(rotation=30, ha="right")
        fig.tight_layout(); fig.savefig(figures_dir / "category_recall_comparison.png", dpi=160); plt.close(fig)

    # Compact report with measured comparisons and explicit interpretation limits.
    pivot = period_df.pivot(index="period", columns="model", values="macro_f1") if not period_df.empty else pd.DataFrame()
    city_comp = city_df.pivot(index="city", columns="model", values="macro_f1") if not city_df.empty else pd.DataFrame()
    lines = ["# Milestone 5A error analysis", "", "Primary analysis uses test predictions on common rows with nonmissing actual and predicted labels.",
             "March 1–24, 2020 is reported separately as a transition period.", ""]
    if not city_comp.empty and {"xgboost", "persistence"}.issubset(city_comp.columns):
        better = city_comp.index[city_comp.xgboost > city_comp.persistence].tolist()
        tied = city_comp.index[np.isclose(city_comp.xgboost, city_comp.persistence)].tolist()
        worse = city_comp.index[city_comp.xgboost < city_comp.persistence].tolist()
        lines += [f"XGBoost exceeds persistence in {len(better)} cities: {', '.join(better) or 'none'}.",
                  f"Ties: {', '.join(tied) or 'none'}.", f"Below persistence: {', '.join(worse) or 'none'}.", "",
                  "Weakest city/model combinations by macro-F1:"]
        lines.extend(f"- {r.city} — {r.model}: macro-F1 {r.macro_f1:.3f} (n={r.n})" for r in city_df.nsmallest(8, "macro_f1").itertuples())
        lines.append("")
    if not pivot.empty:
        for period in PERIODS:
            if period not in pivot.index: continue
            vals = pivot.loc[period].dropna()
            winner = vals.idxmax() if not vals.empty else "none"
            lines.append(f"{period}: {winner} has highest macro-F1 ({vals.max():.3f}); model scores: " + ", ".join(f"{m}={v:.3f}" for m, v in vals.items()) + ".")
        if {"lockdown", "pre_lockdown"}.issubset(pivot.index) and {"xgboost", "persistence"}.issubset(pivot.columns):
            pre_gap = pivot.loc["pre_lockdown", "xgboost"] - pivot.loc["pre_lockdown", "persistence"]
            lock_gap = pivot.loc["lockdown", "xgboost"] - pivot.loc["lockdown", "persistence"]
            lines += ["", f"Persistence relative to XGBoost by macro-F1 gap (XGBoost minus persistence): pre-lockdown {pre_gap:.3f}, lockdown {lock_gap:.3f}.",
                      "This is an observational comparison; it does not establish that lockdown caused a change. Seasonality, category distribution changes, and the short historical record may confound differences."]
    if not category_df.empty:
        lines += ["", "Lowest recall and F1 by model:"]
        for model, grp in category_df.groupby("model"):
            lines.append(f"- {model}: recall lowest for {', '.join(grp.nsmallest(2, 'recall').category)}; F1 lowest for {', '.join(grp.nsmallest(2, 'f1').category)}.")
    lines += ["", f"Common test rows: {len(next(iter(common.values()))):,}.",
              "City metrics with small sample sizes are less stable; inspect sample counts in city_wise_metrics.csv.",
              "All metrics describe saved predictions. No model was retrained or selected using this analysis."]
    (analysis_dir / "analysis_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"coverage": coverage, "city_metrics": city_df, "category_metrics": category_df,
            "period_metrics": period_df, "category_distribution": dist_df, "errors": errors,
            "common_test_rows": len(next(iter(common.values()))) if common else 0}


def main() -> None:
    result = analyze(config.RESULTS_DIR / "predictions", config.RESULTS_DIR / "analysis", config.FIGURES_DIR)
    print(f"Created error analysis for {result['common_test_rows']} common test prediction rows.")


if __name__ == "__main__":
    main()
