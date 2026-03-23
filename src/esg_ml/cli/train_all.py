from esg_ml.logger import get_logger
from esg_ml.pipelines.env_pipeline import EnvTrainingPipeline
from esg_ml.pipelines.social_pipeline import SocialTrainingPipeline
from esg_ml.pipelines.gov_pipeline import GovTrainingPipeline


logger = get_logger(__name__)


def main():
    pipelines = [
        EnvTrainingPipeline(),
        SocialTrainingPipeline(),
        GovTrainingPipeline(),
    ]

    results = {}
    for pipeline in pipelines:
        metrics = pipeline.run()
        results[pipeline.model_name] = metrics

    logger.info("All training completed: %s", results)


if __name__ == "__main__":
    main()