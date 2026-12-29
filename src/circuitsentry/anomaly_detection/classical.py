"""Classical unsupervised anomaly-detection pipelines and threshold calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


@dataclass(frozen=True)
class ClassicalModelConfig:
    """Hyperparameters for a classical unsupervised anomaly detector."""

    algorithm: str  # "isolation_forest" or "one_class_svm"
    random_state: int = 42
    use_pca: bool = False
    pca_variance_ratio: float = 0.95
    # Isolation Forest params
    if_n_estimators: int = 300
    if_max_samples: str | int = "auto"
    if_contamination: str | float = "auto"
    # One-Class SVM params
    ocsvm_kernel: str = "rbf"
    ocsvm_nu: float = 0.05
    ocsvm_gamma: str | float = "scale"


class ClassicalAnomalyPipeline:
    """Leakage-free wrapper: StandardScaler -> optional PCA -> IF/OCSVM.

    Enforces the score convention: higher anomaly score = more anomalous.
    """

    def __init__(self, config: ClassicalModelConfig) -> None:
        self.config = config
        self.scaler = StandardScaler()
        self.pca: PCA | None = (
            PCA(n_components=config.pca_variance_ratio, svd_solver="full", random_state=config.random_state)
            if config.use_pca
            else None
        )
        if config.algorithm == "isolation_forest":
            self.detector = IsolationForest(
                n_estimators=config.if_n_estimators,
                max_samples=config.if_max_samples,
                contamination=config.if_contamination,
                random_state=config.random_state,
                n_jobs=1,
            )
        elif config.algorithm == "one_class_svm":
            self.detector = OneClassSVM(
                kernel=config.ocsvm_kernel,
                nu=config.ocsvm_nu,
                gamma=config.ocsvm_gamma,
            )
        else:
            raise ValueError(f"Unsupported algorithm: {config.algorithm}")
        self._is_fitted = False

    def fit(self, x_train_normal: np.ndarray) -> "ClassicalAnomalyPipeline":
        """Fit scaler, optional PCA, and detector exclusively on normal training features."""
        if x_train_normal.ndim != 2 or x_train_normal.shape[0] < 2:
            raise ValueError(f"Expected 2D training array with >=2 samples, got {x_train_normal.shape}")
        if not np.isfinite(x_train_normal).all():
            raise ValueError("Training features contain non-finite values.")

        x_scaled = self.scaler.fit_transform(x_train_normal)
        x_proj = self.pca.fit_transform(x_scaled) if self.pca is not None else x_scaled
        self.detector.fit(x_proj)
        self._is_fitted = True
        return self

    def transform_features(self, x: np.ndarray) -> np.ndarray:
        """Apply fitted scaler and optional PCA without refitting."""
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted before calling transform_features.")
        x_scaled = self.scaler.transform(x)
        return self.pca.transform(x_scaled) if self.pca is not None else x_scaled

    def score_samples(self, x: np.ndarray) -> np.ndarray:
        """Return uncalibrated anomaly scores where higher score = more anomalous."""
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted before scoring.")
        if not np.isfinite(x).all():
            raise ValueError("Input features contain non-finite values.")
        x_proj = self.transform_features(x)
        # Both IsolationForest and OneClassSVM return higher decision_function for inliers;
        # negating ensures higher score = more anomalous.
        scores = -self.detector.decision_function(x_proj)
        return np.asarray(scores, dtype=np.float64)

    def pca_metadata(self, input_dim: int) -> dict[str, Any]:
        """Return retained dimensionality and explained variance metadata."""
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted before reading PCA metadata.")
        if self.pca is None:
            return {
                "pca_enabled": False,
                "input_dim": int(input_dim),
                "retained_dim": int(input_dim),
                "explained_variance_ratio_sum": 1.0,
            }
        return {
            "pca_enabled": True,
            "input_dim": int(input_dim),
            "retained_dim": int(self.pca.n_components_),
            "explained_variance_ratio_sum": round(float(self.pca.explained_variance_ratio_.sum()), 6),
        }


def calibrate_normal_quantile_thresholds(
    val_normal_scores: np.ndarray,
    quantiles: list[float],
) -> dict[str, float]:
    """Compute candidate anomaly thresholds from val_normal scores only."""
    if val_normal_scores.ndim != 1 or len(val_normal_scores) == 0:
        raise ValueError("val_normal_scores must be a non-empty 1D array.")
    if not np.isfinite(val_normal_scores).all():
        raise ValueError("val_normal_scores contains non-finite values.")

    thresholds: dict[str, float] = {}
    for q in quantiles:
        if not (0.0 < q < 1.0):
            raise ValueError(f"Quantile must be in (0, 1), got {q}")
        label = f"p{q * 100:g}"
        thresholds[label] = float(np.quantile(val_normal_scores, q))
    return thresholds
