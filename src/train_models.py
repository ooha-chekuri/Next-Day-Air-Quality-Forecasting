"""Train and evaluate Milestone 3 baseline, Random Forest, and XGBoost."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config  # noqa: E402
from src import baseline, data_loader, evaluate  # noqa: E402

FEATURE_SCHEMA_PATH = config.DATA_CLEAN / "feature_schema.json"
PROCESSED_SPLITS = {"train": config.DATA_CLEAN / "train.csv",
                    "validation": config.DATA_CLEAN / "validation.csv",
                    "test": config.DATA_CLEAN / "test.csv"}
IDENTIFIERS = [config.CITY_COL, config.DATE_COL, "target_date"]
TARGET = "target"
MODEL_CONFIG = {
    "random_forest": {"n_estimators": 300, "min_samples_leaf": 3,
                      "random_state": 42, "class_weight": "balanced"},
    "xgboost": {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.05,
                "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42,
                "objective": "multi:softprob", "num_class": len(config.CATEGORY_ORDER),
                "eval_metric": "mlogloss", "n_jobs": -1},
}


def read_feature_schema(path: Path = FEATURE_SCHEMA_PATH) -> list[str]:
    schema = json.loads(Path(path).read_text(encoding="utf-8"))
    features = schema.get("feature_names")
    if not isinstance(features, list) or schema.get("feature_count") != len(features):
        raise ValueError("Malformed feature schema")
    if schema.get("target_column") != TARGET:
        raise ValueError(f"Expected target column {TARGET!r}")
    if "target" in features or config.BUCKET_COL in features or set(features) & set(IDENTIFIERS):
        raise ValueError("Feature schema includes a target or metadata column")
    if len(features) != 76:
        raise ValueError(f"Expected 76 approved features, found {len(features)}")
    return features


def load_split(name: str, feature_names: list[str]) -> pd.DataFrame:
    """Read and validate one partition without changing its row order."""
    if name not in PROCESSED_SPLITS:
        raise ValueError(f"Unknown split: {name}")
    frame = pd.read_csv(PROCESSED_SPLITS[name], parse_dates=[config.DATE_COL, "target_date"])
    required = [*IDENTIFIERS, TARGET, *feature_names]
    if list(frame.columns) != required:
        raise ValueError(f"{name} columns do not exactly match feature schema and metadata")
    if frame[TARGET].isna().any() or not frame[TARGET].isin(config.CATEGORY_ORDER).all():
        raise ValueError(f"{name} has missing or unknown target labels")
    if not (frame["target_date"] == frame[config.DATE_COL] + pd.Timedelta(days=1)).all():
        raise ValueError(f"{name} has target dates misaligned with origin dates")
    numeric = frame[feature_names].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError(f"{name} has missing or infinite feature values")
    if frame.duplicated([config.CITY_COL, config.DATE_COL]).any():
        raise ValueError(f"{name} has duplicate city/origin keys")
    return frame


def feature_matrix(frame: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
    """Return model inputs in the exact persisted order."""
    if "target" in feature_names or config.BUCKET_COL in feature_names:
        raise ValueError("Target information cannot be used as a model input")
    return frame.loc[:, feature_names]


def fit_classifiers(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Fit both classifiers from training data only; no validation/test inputs."""
    if len(X_train) != len(y_train) or len(X_train) == 0:
        raise ValueError("Training feature and target rows must be non-empty and aligned")
    unknown = set(pd.Series(y_train).unique()) - set(config.CATEGORY_ORDER)
    if unknown:
        raise ValueError(f"Unknown training labels: {sorted(unknown)}")
    index = {label: i for i, label in enumerate(config.CATEGORY_ORDER)}
    encoded = np.asarray([index[label] for label in y_train], dtype=np.int32)
    rf = RandomForestClassifier(**MODEL_CONFIG["random_forest"])
    rf.fit(X_train, y_train)
    xgb = XGBClassifier(**MODEL_CONFIG["xgboost"])
    weights = compute_sample_weight(class_weight="balanced", y=encoded)
    xgb.fit(X_train, encoded, sample_weight=weights)
    return {"random_forest": rf, "xgboost": xgb}


def predict_labels(model_name: str, model, X: pd.DataFrame) -> list[str]:
    """Return predictions in AQI category names using fixed category order."""
    if model_name == "random_forest":
        return model.predict(X).tolist()
    probabilities = model.predict_proba(X)
    ids = np.asarray(model.classes_, dtype=int)
    id_order = np.asarray([ids.tolist().index(i) for i in range(len(config.CATEGORY_ORDER))])
    predictions = probabilities[:, id_order].argmax(axis=1)
    return [config.CATEGORY_ORDER[i] for i in predictions]


def save_predictions(model_name: str, split: str, frame: pd.DataFrame,
                     current: pd.Series, predicted: list[str], directory: Path) -> None:
    out = frame[[config.CITY_COL, config.DATE_COL, "target_date", TARGET]].copy()
    out["current_category"] = current.to_numpy()
    out["prediction"] = predicted
    directory.mkdir(parents=True, exist_ok=True)
    out.to_csv(directory / f"{model_name}_{split}_predictions.csv", index=False)


def run_training_pipeline() -> dict:
    """Train on train, assess validation, then load and score the test split."""
    features = read_feature_schema()
    train = load_split("train", features)
    validation = load_split("validation", features)
    fitted = fit_classifiers(feature_matrix(train, features), train[TARGET])
    predictions: dict[str, dict[str, list[str]]] = {"persistence": {}, "random_forest": {}, "xgboost": {}}
    for split, frame in (("train", train), ("validation", validation)):
        X = feature_matrix(frame, features)
        for model_name, model in fitted.items():
            predictions[model_name][split] = predict_labels(model_name, model, X)

    # Configurations are fixed above and validation predictions are complete.
    # Only now load raw labels for persistence and test evaluation.
    raw = data_loader.load_city_day()
    current = {
        "train": baseline.align_current_categories(train, raw),
        "validation": baseline.align_current_categories(validation, raw),
    }
    for split in ("train", "validation"):
        predictions["persistence"][split] = current[split].tolist()

    validation_metrics = {
        model_name: evaluate.evaluate_predictions(validation[TARGET].tolist(), by_split["validation"])
        for model_name, by_split in predictions.items()
    }
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (config.METRICS_DIR / "validation_model_assessment.json").write_text(
        json.dumps(validation_metrics, indent=2) + "\n", encoding="utf-8")

    # Test rows are not loaded until classifiers are fit and validation assessed.
    test = load_split("test", features)
    current["test"] = baseline.align_current_categories(test, raw)
    predictions["persistence"]["test"] = current["test"].tolist()
    for model_name, model in fitted.items():
        predictions[model_name]["test"] = predict_labels(model_name, model, feature_matrix(test, features))

    metrics = {}
    all_frames = {"train": train, "validation": validation, "test": test}
    prediction_dir = config.RESULTS_DIR / "predictions"
    for model_name, by_split in predictions.items():
        metrics[model_name] = {}
        for split, predicted in by_split.items():
            frame = all_frames[split]
            metrics[model_name][split] = evaluate.evaluate_predictions(frame[TARGET].tolist(), predicted)
            save_predictions(model_name, split, frame, current[split], predicted, prediction_dir)
    evaluate.write_evaluation_outputs(metrics, config.METRICS_DIR, config.FIGURES_DIR)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted["random_forest"], config.MODELS_DIR / "random_forest.joblib")
    joblib.dump(fitted["xgboost"], config.MODELS_DIR / "xgboost.joblib")
    metadata = {"feature_names": features, "target": TARGET, "class_order": config.CATEGORY_ORDER,
                "train_rows": len(train), "validation_rows": len(validation),
                "test_rows": len(test), "model_config": MODEL_CONFIG,
                "xgboost_class_imbalance": "balanced sample weights computed from training labels only"}
    (config.MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    result = run_training_pipeline()
    print(json.dumps({model: {split: {key: values[key] for key in
                                     ("accuracy", "macro_f1", "weighted_f1", "within_one_category_accuracy")}
                               for split, values in splits.items()}
                      for model, splits in result.items()}, indent=2))
