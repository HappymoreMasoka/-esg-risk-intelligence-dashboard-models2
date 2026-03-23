from pathlib import Path
import joblib

from esg_ml.utils import ensure_dir, save_json


def save_joblib(obj, path: Path) -> None:
    ensure_dir(path.parent)
    joblib.dump(obj, path)


def load_joblib(path: Path):
    return joblib.load(path)


def save_metrics(metrics: dict, path: Path) -> None:
    save_json(metrics, path)


def save_feature_names(feature_names: list[str], path: Path) -> None:
    save_json({"feature_names": feature_names}, path)