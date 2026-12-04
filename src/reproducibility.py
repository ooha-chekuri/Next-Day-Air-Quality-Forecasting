"""Capture local software versions and saved experimental configuration."""
from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs import config  # noqa: E402
from src.data_loader import sha256_of_file  # noqa: E402
from src.train_models import MODEL_CONFIG  # noqa: E402
from src.train_tcn import TCN_CONFIG  # noqa: E402

PACKAGES = ["pandas", "numpy", "scikit-learn", "xgboost", "torch", "joblib",
            "matplotlib", "seaborn", "streamlit", "shap", "pytest"]


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_record(project_root: Path = config.PROJECT_ROOT) -> dict:
    project_root = Path(project_root)
    model_dir = project_root / "results" / "models"
    model_metadata = json.loads((model_dir / "model_metadata.json").read_text(encoding="utf-8"))
    tcn_metadata = {name: json.loads((model_dir / f"{name}_metadata.json").read_text(encoding="utf-8"))
                    for name in ("tcn_30d", "tcn_60d")}
    raw_path = project_root / "data" / "raw" / config.CITY_DAY_FILENAME
    versions = {name: _version(name) for name in PACKAGES}
    return {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "python_implementation": platform.python_implementation(),
        "platform": platform.platform(), "libraries": versions,
        "dataset": {"name": "Air Quality Data in India (2015-2020)",
                    "publisher_or_host": "Kaggle", "file": "city_day.csv",
                    "sha256": sha256_of_file(raw_path) if raw_path.exists() else None,
                    "license_text_in_repository": False},
        "class_order": config.CATEGORY_ORDER,
        "selected_cities": config.EXPECTED_SELECTED_CITIES,
        "split_target_dates": {"train_end": config.TRAIN_END,
                                "validation": [config.VAL_START, config.VAL_END],
                                "test": [config.TEST_START, config.TEST_END]},
        "model_configurations": model_metadata.get("model_config", MODEL_CONFIG),
        "tcn_training_configuration": TCN_CONFIG,
        "tcn_selected_checkpoints": tcn_metadata,
        "seed": config.SEED,
        "notes": ["Python/library versions describe the environment in which this record was captured.",
                  "Saved model configurations and TCN checkpoint metadata describe the existing artifacts.",
                  "The repository has no project specification PDF or Kaggle license text; verify the dataset page's current license before redistribution."],
    }


def main() -> None:
    output = config.RESULTS_DIR / "reproducibility" / "environment_versions.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(environment_record(), indent=2) + "\n", encoding="utf-8")
    print(f"Recorded environment and saved experiment metadata in {output}")


if __name__ == "__main__":
    main()
