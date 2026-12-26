"""Portable intensity-texture logistic inference."""
import numpy as np
from scipy.special import expit

class IdentityClassifier:
    def __init__(self, mean, scale, coefficients, intercept, classes):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.coefficients = np.asarray(coefficients, dtype=np.float64)
        self.intercept = np.asarray(intercept, dtype=np.float64)
        if self.mean.shape != (24,) or self.scale.shape != (24,):
            raise ValueError("Unexpected identity feature dimension.")
        if self.coefficients.shape != (1, 24) or self.intercept.shape != (1,):
            raise ValueError("Unexpected logistic regression dimensions.")
        if not np.array_equal(classes, [0, 1]):
            raise ValueError("Identity class order must be support, crystal.")
        if not all(np.isfinite(a).all() for a in
                   (self.mean, self.scale, self.coefficients, self.intercept)):
            raise ValueError("Non-finite identity parameters.")
        if np.any(self.scale <= 0):
            raise ValueError("Invalid scaler.")

    def predict_proba(self, features):
        x = np.asarray(features, dtype=np.float32).copy()
        if x.ndim != 2 or x.shape[1] != 24 or not np.isfinite(x).all():
            raise ValueError("Expected finite 24-feature input.")
        x -= self.mean
        x /= self.scale
        p = expit((x @ self.coefficients.T + self.intercept).ravel())
        return np.column_stack((1 - p, p))

