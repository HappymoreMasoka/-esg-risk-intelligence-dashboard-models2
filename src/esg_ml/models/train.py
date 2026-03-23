from sklearn.pipeline import Pipeline

from esg_ml.models.evaluate import regression_metrics


def train_model(model, preprocessor, X_train, y_train) -> Pipeline:
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate_model(pipeline, X_test, y_test) -> dict:
    preds = pipeline.predict(X_test)
    return regression_metrics(y_test, preds)