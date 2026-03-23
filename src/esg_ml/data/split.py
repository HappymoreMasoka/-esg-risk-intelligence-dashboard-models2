from sklearn.model_selection import train_test_split


def split_data(X, y, test_size: float, random_state: int):
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )