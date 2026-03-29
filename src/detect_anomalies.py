import numpy as np


def compute_residual(measured, predicted):
    return np.asarray(measured) - np.asarray(predicted)


def compute_thresholds(residual_normal, n_sigma=3):
    residual_normal = np.asarray(residual_normal)
    mu = np.mean(residual_normal)
    sigma = np.std(residual_normal)
    lower = mu - n_sigma * sigma
    upper = mu + n_sigma * sigma
    return lower, upper, mu, sigma


def detect_anomalies(residual, lower, upper):
    residual = np.asarray(residual)
    return (residual < lower) | (residual > upper)
