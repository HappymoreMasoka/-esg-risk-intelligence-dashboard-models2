from pathlib import Path

from esg_ml.data.loader import load_dataset
from esg_ml.data.validation import validate_required_columns
from esg_ml.data.split import split_data
from esg_ml.features.engineering import build_feature_frame
from esg_ml.features.preprocessors import build_preprocessor
from esg_ml.features.selectors import FEATURES_BY_MODEL, TARGETS
from esg_ml.logger import get_logger
from esg_ml.models.registry import get_model
from esg_ml.models.save_load import save_feature_names, save_joblib, save_metrics
from esg_ml.models.train import evaluate_model, train_model
from esg_ml.paths import ARTIFACTS_DIR, RAW_DATA_FILE


logger = get_logger(__name__)


class BaseTrainingPipeline:
    def __init__(self, config):
        self.config = config
        self.model_name = config.model_name
        self.target = config.target
        self.artifact_dir = ARTIFACTS_DIR / self.model_name

    def run(self) -> dict:
        logger.info("Starting pipeline for model: %s", self.model_name)

        df = load_dataset(str(RAW_DATA_FILE))
        validate_required_columns(df)
        df = build_feature_frame(df)

        feature_names = [
            col for col in FEATURES_BY_MODEL[self.model_name] if col in df.columns
        ]

        target_name = TARGETS[self.model_name]

        train_df = df[feature_names + [target_name]].dropna(subset=[target_name]).copy()

        X = train_df[feature_names]
        y = train_df[target_name]

        X_train, X_test, y_train, y_test = split_data(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
        )

        preprocessor = build_preprocessor(X_train)
        model = get_model(self.config.model_type, self.config.model_params)

        pipeline = train_model(model, preprocessor, X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)

        save_joblib(pipeline, self.artifact_dir / "model.joblib")
        save_metrics(metrics, self.artifact_dir / "metrics.json")
        save_feature_names(feature_names, self.artifact_dir / "feature_names.json")

        logger.info("Finished %s pipeline with metrics: %s", self.model_name, metrics)
        return metrics