import pandas as pd

from esg_ml.logger import get_logger

logger = get_logger(__name__)


def load_dataset(path: str) -> pd.DataFrame:
    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path)
    logger.info("Dataset loaded with shape %s", df.shape)
    return df