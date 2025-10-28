import numpy as np
from sklearn.metrics import mean_absolute_error


def simple_average(preds):
    # preds: list of arrays
    return np.mean(np.vstack(preds), axis=0)


def evaluate_mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)
