from dataclasses import dataclass


@dataclass
class ModelArtifacts:
    model_path: str
    preprocessor_path: str
    metrics_path: str
    feature_names_path: str