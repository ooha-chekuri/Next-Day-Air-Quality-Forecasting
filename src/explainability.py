"""Feature importance and optional SHAP explanations for the saved XGBoost model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config  # noqa: E402

GROUP_ORDER = ["Pollutant measurements", "AQI history", "Lag features",
               "Rolling averages", "Calendar features", "City features",
               "Missingness indicators"]


def feature_group(name: str) -> str:
    if name.endswith("_was_missing"):
        return "Missingness indicators"
    if name.startswith("city_"):
        return "City features"
    if name in {"month_sin", "month_cos", "day_of_week"}:
        return "Calendar features"
    if "_rolling_mean_" in name:
        return "Rolling averages"
    if name == "AQI" or name.startswith("AQI_"):
        return "AQI history"
    if "_lag_" in name:
        return "Lag features"
    return "Pollutant measurements"


def booster_gain_importance(model, feature_names: list[str]) -> pd.DataFrame:
    """Extract native XGBoost gain and retain features with zero gain."""
    gain = model.get_booster().get_score(importance_type="gain")
    rows = []
    for index, feature in enumerate(feature_names):
        value = gain.get(feature, gain.get(f"f{index}", 0.0))
        rows.append({"feature": feature, "gain": float(value), "group": feature_group(feature)})
    frame = pd.DataFrame(rows)
    total = float(frame.gain.sum())
    frame["gain_share"] = frame.gain / total if total > 0 else 0.0
    return frame.sort_values(["gain", "feature"], ascending=[False, True]).reset_index(drop=True)


def run_explainability(project_root: Path = config.PROJECT_ROOT,
                       shap_sample_size: int = 250) -> dict:
    """Write gain-based importance and validation-only SHAP outputs if available."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    project_root = Path(project_root)
    output = project_root / "results" / "explainability"
    output.mkdir(parents=True, exist_ok=True)
    models_dir = project_root / "results" / "models"
    metadata = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    features = metadata["feature_names"]
    model = joblib.load(models_dir / "xgboost.joblib")
    importance = booster_gain_importance(model, features)
    importance.to_csv(output / "xgboost_gain_importance.csv", index=False)
    grouped = (importance.groupby("group", as_index=False).agg(gain=("gain", "sum"),
                                                               gain_share=("gain_share", "sum")))
    grouped["group"] = pd.Categorical(grouped.group, categories=GROUP_ORDER, ordered=True)
    grouped = grouped.sort_values("group").reset_index(drop=True)
    grouped.to_csv(output / "grouped_gain_importance.csv", index=False)

    top = importance.head(20).sort_values("gain")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(top.feature, top.gain, color="#3976a8")
    ax.set(title="XGBoost top 20 features by gain", xlabel="Average gain", ylabel="Feature")
    fig.tight_layout(); fig.savefig(output / "xgboost_gain_top20.png", dpi=170); plt.close(fig)
    group_plot = grouped.dropna(subset=["group"]).copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(group_plot.group.astype(str), group_plot.gain_share, color="#59a14f")
    ax.set(title="XGBoost gain by feature group", ylabel="Share of total gain")
    ax.tick_params(axis="x", labelrotation=25); fig.tight_layout()
    fig.savefig(output / "xgboost_grouped_gain.png", dpi=170); plt.close(fig)

    validation = pd.read_csv(project_root / "data" / "clean" / "validation.csv")
    x_val = validation.loc[:, features].replace([np.inf, -np.inf], np.nan).dropna()
    sample_n = min(shap_sample_size, len(x_val))
    # Deterministic, label-independent validation sample. No test data is read.
    sample = x_val.sample(n=sample_n, random_state=config.SEED).sort_index()
    class_counts = validation.target.value_counts()
    target_class = str(class_counts.reindex(config.CATEGORY_ORDER).fillna(0).idxmax())
    shap_status = {"available": False, "method": "xgboost native gain fallback",
                   "sample_rows": int(sample_n), "class_explained": target_class}
    shap_csv_path = output / "shap_global_importance.csv"
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        raw_values = explainer.shap_values(sample)
        class_index = config.CATEGORY_ORDER.index(target_class)
        if isinstance(raw_values, list):
            values = np.asarray(raw_values[class_index])
        else:
            values = np.asarray(raw_values)
            if values.ndim == 3:
                if values.shape[:2] == (len(sample), len(features)):
                    values = values[:, :, class_index]
                elif values.shape[1:] == (len(sample), len(features)):
                    values = values[class_index, :, :]
                else:
                    raise ValueError(f"Unexpected multiclass SHAP output shape: {values.shape}")
        if values.shape != (len(sample), len(features)):
            raise ValueError(f"Unexpected SHAP matrix shape: {values.shape}")
        shap_importance = pd.DataFrame({"feature": features,
                                       "mean_abs_shap": np.abs(values).mean(axis=0)})
        shap_importance["group"] = shap_importance.feature.map(feature_group)
        shap_importance.sort_values("mean_abs_shap", ascending=False).to_csv(shap_csv_path, index=False)
        plt.figure(figsize=(10, 8))
        shap.summary_plot(values, sample, feature_names=features, max_display=20, show=False)
        plt.title(f"Validation SHAP summary: {target_class} class")
        plt.tight_layout(); plt.savefig(output / "shap_summary_validation.png", dpi=170, bbox_inches="tight"); plt.close()
        shap_status.update({"available": True, "method": "TreeExplainer; validation sample only",
                            "shap_version": getattr(shap, "__version__", "unknown")})
    except Exception as exc:
        shap_status["reason"] = f"{type(exc).__name__}: {exc}"
        # Gain is the primary supported result; SHAP remains optional.
    (output / "shap_status.json").write_text(json.dumps(shap_status, indent=2) + "\n", encoding="utf-8")

    top_lines = [f"- `{row.feature}` ({row.gain_share:.1%} of total gain)"
                 for row in importance.head(10).itertuples()]
    group_lines = [f"- {str(row.group)}: {row.gain_share:.1%}"
                   for row in group_plot.sort_values("gain_share", ascending=False).itertuples()]
    shap_text = (f"A SHAP summary for the {target_class} class was computed from a deterministic sample of {sample_n} validation rows."
                 if shap_status["available"] else
                 f"SHAP was unavailable for this run ({shap_status.get('reason', 'not installed')}); native XGBoost gain is provided as the documented alternative.")
    report = ["# XGBoost feature importance and explainability", "",
              "Importance is extracted from the existing saved XGBoost model. No fitting or model selection is performed.",
              "Native gain is a model split-utility measure; it is not causal evidence or a direction-of-effect estimate.", "",
              "## Highest gain features", *top_lines, "", "## Gain by feature group", *group_lines,
              "", shap_text,
              "The SHAP class shown is the most frequent validation target category; only validation features were used for SHAP.",
              "The test split was not loaded for this analysis.", ""]
    (output / "explainability_summary.md").write_text("\n".join(report), encoding="utf-8")
    return {"importance": importance, "grouped": grouped, "shap_status": shap_status,
            "output_dir": output}


def main() -> None:
    result = run_explainability()
    print(f"Saved XGBoost feature importance to {result['output_dir']}")
    print(json.dumps(result["shap_status"], indent=2))


if __name__ == "__main__":
    main()
