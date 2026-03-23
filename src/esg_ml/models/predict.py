import pandas as pd

from esg_ml.features.engineering import build_feature_frame


def predict_one(pipeline, input_df: pd.DataFrame):
    input_df = build_feature_frame(input_df)
    return pipeline.predict(input_df)