"""Train two TCN sequence-length experiments with validation early stopping."""
from __future__ import annotations

import json
import random
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config  # noqa: E402
from src import data_loader, evaluate, train_models  # noqa: E402
from src.tcn_data import (SequenceSplit, apply_scaler, build_sequence_splits,
                          fit_training_scaler, make_daily_history)
from src.tcn_model import AQITCN

TCN_CONFIG = {
    "sequence_lengths": [30, 60],
    "seeds": [42, 43, 44],
    "max_epochs": 50,
    "patience": 7,
    "batch_size": 256,
    "num_threads": 4,
    "learning_rate": 0.001,
    "channels": [16, 16, 16, 16],
    "kernel_size": 3,
    "dropout": 0.2,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def training_class_weights(y_train: np.ndarray, num_classes: int = 6) -> torch.Tensor:
    """Compute inverse-frequency class weights using training labels only."""
    labels, counts = np.unique(np.asarray(y_train, dtype=np.int64), return_counts=True)
    if np.any(labels < 0) or np.any(labels >= num_classes):
        raise ValueError("Training labels fall outside the six configured classes")
    if len(y_train) == 0:
        raise ValueError("Cannot calculate class weights from an empty training set")
    weights = np.zeros(num_classes, dtype=np.float32)
    weights[labels] = len(y_train) / (len(labels) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def _loader(data: SequenceSplit, batch_size: int, shuffle: bool, seed: int | None = None):
    dataset = TensorDataset(torch.from_numpy(data.X), torch.from_numpy(data.y))
    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=generator, num_workers=0)


def _score_model(model: AQITCN, loader: DataLoader, criterion: nn.Module,
                 device: torch.device) -> tuple[float, float, list[int], list[int]]:
    model.eval()
    total_loss, total_rows = 0.0, 0
    actual, predicted = [], []
    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            logits = model(features)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * len(labels)
            total_rows += len(labels)
            actual.extend(labels.cpu().numpy().tolist())
            predicted.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    if total_rows == 0:
        raise ValueError("Cannot score an empty sequence split")
    macro = f1_score(actual, predicted, labels=list(range(len(config.CATEGORY_ORDER))),
                     average="macro", zero_division=0)
    return total_loss / total_rows, float(macro), actual, predicted


def train_one_seed(train: SequenceSplit, validation: SequenceSplit, sequence_length: int,
                   seed: int, checkpoint_path: Path | None = None,
                   training_config: dict | None = None,
                   device: torch.device | None = None) -> tuple[AQITCN, pd.DataFrame, dict]:
    """Fit a single seed and return the checkpoint with best validation macro-F1."""
    options = {**TCN_CONFIG, **(training_config or {})}
    if len(train.y) == 0 or len(validation.y) == 0:
        raise ValueError("Training and validation sequences must both be non-empty")
    if train.X.shape[1:] != validation.X.shape[1:] or train.X.shape[1] != sequence_length:
        raise ValueError("Training/validation sequence shapes do not match configuration")
    torch.set_num_threads(int(options["num_threads"]))
    set_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = training_class_weights(train.y, len(config.CATEGORY_ORDER)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    model = AQITCN(input_features=train.X.shape[2], num_classes=len(config.CATEGORY_ORDER),
                   channels=tuple(options["channels"]), kernel_size=options["kernel_size"],
                   dropout=options["dropout"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=options["learning_rate"])
    train_loader = _loader(train, options["batch_size"], True, seed)
    train_eval_loader = _loader(train, options["batch_size"], False)
    validation_loader = _loader(validation, options["batch_size"], False)
    best_score, best_epoch, stale_epochs = -1.0, 0, 0
    best_state = None
    history = []
    for epoch in range(1, options["max_epochs"] + 1):
        model.train()
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
        train_loss, train_macro, _, _ = _score_model(model, train_eval_loader, criterion, device)
        val_loss, val_macro, _, _ = _score_model(model, validation_loader, criterion, device)
        history.append({"sequence_length": sequence_length, "seed": seed, "epoch": epoch,
                        "train_loss": train_loss, "train_macro_f1": train_macro,
                        "validation_loss": val_loss, "validation_macro_f1": val_macro})
        if val_macro > best_score:
            best_score, best_epoch, stale_epochs = val_macro, epoch, 0
            best_state = {name: tensor.detach().cpu().clone()
                          for name, tensor in model.state_dict().items()}
            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": best_state, "sequence_length": sequence_length,
                            "seed": seed, "best_epoch": best_epoch, "validation_macro_f1": best_score,
                            "model_config": {"input_features": train.X.shape[2],
                                             "num_classes": len(config.CATEGORY_ORDER),
                                             "channels": options["channels"],
                                             "kernel_size": options["kernel_size"],
                                             "dropout": options["dropout"]}}, checkpoint_path)
        else:
            stale_epochs += 1
            if stale_epochs >= options["patience"]:
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    best = {"seed": seed, "best_epoch": best_epoch,
            "best_validation_macro_f1": float(best_score),
            "training_class_weights": weights.cpu().tolist(),
            "epochs_trained": len(history)}
    return model, pd.DataFrame(history), best


def predict_sequences(model: AQITCN, split: SequenceSplit, device: torch.device | None = None) -> list[str]:
    """Predict labels in configured class order from a selected checkpoint."""
    if len(split.y) == 0:
        raise ValueError("Cannot predict an empty sequence split")
    device = device or next(model.parameters()).device
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(split.y), TCN_CONFIG["batch_size"]):
            x = torch.from_numpy(split.X[start:start + TCN_CONFIG["batch_size"]]).to(device)
            outputs.extend(model(x).argmax(dim=1).cpu().numpy().tolist())
    return [config.CATEGORY_ORDER[i] for i in outputs]


def _actual_labels(split: SequenceSplit) -> list[str]:
    return [config.CATEGORY_ORDER[i] for i in split.y]


def _write_predictions(name: str, split_name: str, split: SequenceSplit,
                       predicted: list[str], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = split.metadata.copy()
    frame["actual"] = frame.pop("target")
    frame["predicted"] = predicted
    frame.to_csv(output_dir / f"{name}_{split_name}_predictions.csv", index=False)


def run_tcn_experiments() -> dict:
    """Fit both window lengths, select seeds by validation, then score test once."""
    features = train_models.read_feature_schema()
    raw = data_loader.load_city_day()
    artifact_path = config.DATA_CLEAN / "preprocessing_artifacts.json"
    imputer = json.loads(artifact_path.read_text(encoding="utf-8"))
    # Do not construct test-period features or targets before model/seed
    # selection. Validation examples need history only through their target end.
    train_validation_raw = raw.loc[pd.to_datetime(raw[config.DATE_COL]) <= pd.Timestamp(config.VAL_END)].copy()
    panel = make_daily_history(train_validation_raw, imputer)
    scaler, scaled_columns, scaler_info = fit_training_scaler(train_validation_raw, panel, features)
    scaled_panel = apply_scaler(panel, scaler, scaled_columns)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, config.MODELS_DIR / "tcn_feature_scaler.joblib")
    scaler_schema = {"feature_names": features, "scaled_columns": scaled_columns,
                     "passthrough_columns": [c for c in features if c not in scaled_columns],
                     "scaler": "sklearn.preprocessing.StandardScaler", **scaler_info}
    (config.MODELS_DIR / "tcn_feature_schema.json").write_text(
        json.dumps(scaler_schema, indent=2) + "\n", encoding="utf-8")

    all_counts = []
    selected: dict[int, tuple[AQITCN, int, dict, dict]] = {}
    validation_results = {}
    seed_results = []
    history_dir = config.RESULTS_DIR / "tcn_history"
    checkpoint_dir = config.MODELS_DIR / "tcn_seeds"
    for length in TCN_CONFIG["sequence_lengths"]:
        splits, counts = build_sequence_splits(train_validation_raw, scaled_panel, features, length,
                                               split_names=("train", "validation"))
        all_counts.append(counts)
        if len(splits["train"].y) == 0 or len(splits["validation"].y) == 0:
            raise ValueError(f"Insufficient {length}-day sequences for train or validation")
        seed_candidates = []
        for seed in TCN_CONFIG["seeds"]:
            checkpoint = checkpoint_dir / f"tcn_{length}d_seed_{seed}.pt"
            print(f"Training TCN sequence_length={length}, seed={seed}", flush=True)
            model, history, best = train_one_seed(splits["train"], splits["validation"],
                                                  length, seed, checkpoint)
            history_dir.mkdir(parents=True, exist_ok=True)
            history.to_csv(history_dir / f"tcn_{length}d_seed_{seed}_history.csv", index=False)
            val_prediction = predict_sequences(model, splits["validation"])
            val_metrics = evaluate.evaluate_predictions(_actual_labels(splits["validation"]), val_prediction)
            seed_record = {"sequence_length": length, **best,
                           "validation_metrics": val_metrics,
                           "checkpoint": str(checkpoint.relative_to(config.PROJECT_ROOT))}
            seed_results.append(seed_record)
            seed_candidates.append((best["best_validation_macro_f1"], seed, model, best, val_metrics, checkpoint))
            print(f"Finished TCN sequence_length={length}, seed={seed}, "
                  f"best_epoch={best['best_epoch']}, validation_macro_f1={val_metrics['macro_f1']:.4f}",
                  flush=True)
        # Deterministic tie-break by ascending seed; test data is not consulted.
        _, seed, model, best, val_metrics, checkpoint = max(
            seed_candidates, key=lambda item: (item[0], -item[1]))
        best_checkpoint = config.MODELS_DIR / f"tcn_{length}d_best.pt"
        shutil.copy2(checkpoint, best_checkpoint)
        selected[length] = (model, seed, best, val_metrics)
        validation_results[f"tcn_{length}d"] = val_metrics

    # Both sequence lengths and seeds are now selected using validation only.
    # Extend the feature history for the final test-window build; the scaler is
    # reused unchanged and target labels are first consumed at this point.
    full_panel = make_daily_history(raw, imputer)
    scaled_full_panel = apply_scaler(full_panel, scaler, scaled_columns)

    # Persist validation comparisons and histories before the test split is built.
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    (config.METRICS_DIR / "tcn_validation_metrics.json").write_text(
        json.dumps(validation_results, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame([{k: v for k, v in row.items() if k != "validation_metrics"} | {
        "validation_macro_f1": row["validation_metrics"]["macro_f1"],
        "validation_accuracy": row["validation_metrics"]["accuracy"]} for row in seed_results]
    ).to_csv(config.METRICS_DIR / "tcn_validation_by_seed.csv", index=False)

    test_splits_by_length = {}
    for length in TCN_CONFIG["sequence_lengths"]:
        test_splits, counts = build_sequence_splits(raw, scaled_full_panel, features, length,
                                                    split_names=("test",))
        all_counts.append(counts)
        test_splits_by_length[length] = test_splits["test"]

    sequence_counts = pd.concat(all_counts, ignore_index=True)
    sequence_counts.to_csv(config.METRICS_DIR / "tcn_sequence_counts_by_city.csv", index=False)
    results: dict[str, dict] = {}
    prediction_dir = config.RESULTS_DIR / "predictions"
    for length in TCN_CONFIG["sequence_lengths"]:
        name = f"tcn_{length}d"
        model, seed, best, val_metrics = selected[length]
        train_val_splits, _ = build_sequence_splits(train_validation_raw, scaled_panel, features, length,
                                                    split_names=("train", "validation"))
        results[name] = {
            "train": evaluate.evaluate_predictions(_actual_labels(train_val_splits["train"]),
                                                   predict_sequences(model, train_val_splits["train"])),
            "validation": val_metrics,
        }
        test_split = test_splits_by_length[length]
        test_prediction = predict_sequences(model, test_split)
        results[name]["test"] = evaluate.evaluate_predictions(_actual_labels(test_split), test_prediction)
        for split_name, split_data, predicted in (
            ("train", train_val_splits["train"], predict_sequences(model, train_val_splits["train"])),
            ("validation", train_val_splits["validation"], predict_sequences(model, train_val_splits["validation"])),
            ("test", test_split, test_prediction),
        ):
            _write_predictions(name, split_name, split_data, predicted, prediction_dir)
        checkpoint_metadata = {"sequence_length": length, "selected_seed": seed,
                               "selected_epoch": best["best_epoch"],
                               "validation_macro_f1": best["best_validation_macro_f1"],
                               "class_order": config.CATEGORY_ORDER,
                               "feature_names": features, "scaler_schema": str(
                                   (config.MODELS_DIR / "tcn_feature_schema.json").relative_to(config.PROJECT_ROOT))}
        (config.MODELS_DIR / f"tcn_{length}d_metadata.json").write_text(
            json.dumps(checkpoint_metadata, indent=2) + "\n", encoding="utf-8")

    (config.METRICS_DIR / "tcn_metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    aggregate_rows, category_rows = [], []
    for model_name, by_split in results.items():
        for split_name, metrics in by_split.items():
            aggregate_rows.append({"model": model_name, "split": split_name, "n": metrics["n"],
                                   "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                                   "weighted_f1": metrics["weighted_f1"],
                                   "within_one_category_accuracy": metrics["within_one_category_accuracy"]})
            for category, scores in metrics["per_category"].items():
                category_rows.append({"model": model_name, "split": split_name,
                                      "category": category, **scores})
            evaluate.write_confusion_matrix(
                metrics, f"{model_name} — {split_name.title()}",
                config.FIGURES_DIR / f"confusion_{model_name}_{split_name}.png")
    pd.DataFrame(aggregate_rows).to_csv(config.METRICS_DIR / "tcn_model_comparison.csv", index=False)
    pd.DataFrame(category_rows).to_csv(config.METRICS_DIR / "tcn_per_category_metrics.csv", index=False)
    # Combine saved Milestone 3 comparison metrics with the two TCN candidates.
    prior = pd.read_csv(config.METRICS_DIR / "model_comparison.csv")
    tcn_rows = []
    for model_name, splits in results.items():
        for split_name, metrics in splits.items():
            tcn_rows.append({"model": model_name, "split": split_name, "n": metrics["n"],
                             "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"],
                             "weighted_f1": metrics["weighted_f1"],
                             "within_one_category_accuracy": metrics["within_one_category_accuracy"]})
    pd.concat([prior, pd.DataFrame(tcn_rows)], ignore_index=True).to_csv(
        config.METRICS_DIR / "model_comparison_milestone4.csv", index=False)
    run_metadata = {"config": TCN_CONFIG, "device": str(next(iter(selected.values()))[0].classifier.weight.device),
                    "selected_seeds_by_sequence_length": {str(k): v[1] for k, v in selected.items()},
                    "selection_metric": "validation macro-F1", "test_used_for_selection": False}
    (config.MODELS_DIR / "tcn_run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    output = run_tcn_experiments()
    print(json.dumps({name: {split: {metric: scores[metric] for metric in
                                    ("accuracy", "macro_f1", "weighted_f1",
                                     "within_one_category_accuracy")}
                             for split, scores in splits.items()}
                      for name, splits in output.items()}, indent=2))
