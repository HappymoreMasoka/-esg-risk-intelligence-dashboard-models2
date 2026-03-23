from esg_ml.config import load_train_config
from esg_ml.pipelines.base_pipeline import BaseTrainingPipeline


class SocialTrainingPipeline(BaseTrainingPipeline):
    def __init__(self):
        super().__init__(load_train_config("social"))