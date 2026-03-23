from xgboost import XGBRegressor


def get_model(model_type: str, model_params: dict):
    if model_type == "xgboost_regressor":
        return XGBRegressor(**model_params)

    raise ValueError(f"Unsupported model_type: {model_type}")