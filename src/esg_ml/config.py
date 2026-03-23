from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from esg_ml.paths import CONFIGS_DIR


@dataclass
class TrainConfig:
    model_name: str
    target: str
    random_state: int
    test_size: float
    model_type: str
    model_params: dict[str, Any]


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_train_config(config_name: str) -> TrainConfig:
    config_path = CONFIGS_DIR / f"{config_name}.yaml"
    cfg = load_yaml_config(config_path)

    return TrainConfig(
        model_name=cfg["model_name"],
        target=cfg["target"],
        random_state=cfg["random_state"],
        test_size=cfg["test_size"],
        model_type=cfg["model_type"],
        model_params=cfg["model_params"],
    )