"""Pure model pipeline builders and EPA air-quality classification logic."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeRegressor

from beijing_pm25.config import EpaConfig, ModelsConfig


def build_naive_persistence_predictions(
    y_t_minus_1: np.ndarray,
    horizon: int = 1,
) -> np.ndarray:
    """Builds flat Naive Persistence predictions from the last known causal value ``pm2.5[t-1]``.

    Args:
        y_t_minus_1: 1D array of shape ``(N,)`` containing ``pm2.5[t-1]`` in ``µg/m³``.
        horizon: Forecast horizon in hours (``1`` returns ``(N,)``, ``> 1`` returns tiled ``(N, horizon)``).

    Returns:
        Float32 array of shape ``(N,)`` for ``horizon == 1`` or ``(N, horizon)`` for ``horizon > 1``.

    Raises:
        ValueError: If ``horizon < 1``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}.")
    base = np.asarray(y_t_minus_1, dtype=np.float32).ravel()
    if horizon == 1:
        return base.copy()
    return np.tile(base[:, None], (1, horizon))


def make_tabular_model_pipeline(
    estimator: Any,
    cache_dir: str | None = None,
) -> Pipeline:
    """Wraps a scikit-learn regressor inside a leakage-free Pipeline with optional caching.

    Args:
        estimator: Unfitted scikit-learn regressor estimator.
        cache_dir: Optional filesystem cache directory string for ``Pipeline(memory=...)``.

    Returns:
        Configured ``sklearn.pipeline.Pipeline`` instance.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler(feature_range=(0, 1))),
            ("regressor", clone(estimator)),
        ],
        memory=cache_dir,
    )


def build_candidate_pipelines(
    models_cfg: ModelsConfig | None = None,
    random_state: int = 42,
    cache_dir: str | None = None,
    horizon: int = 1,
) -> dict[str, Pipeline]:
    """Builds the 5 candidate scikit-learn regression pipelines using validated hyperparameters.

    Supports both 1-step forecasting (``horizon=1``) and direct multi-horizon forecasting
    (``horizon > 1``): ``DummyMean``, ``Ridge``, ``DecisionTree``, and ``RandomForest`` use
    native multi-output regression, while ``HistGradientBoosting`` is wrapped in
    ``MultiOutputRegressor(..., n_jobs=-1)`` to train one specialist regressor per horizon step.

    Args:
        models_cfg: Validated model hyperparameter configuration.
        random_state: Deterministic random seed applied to stochastic estimators.
        cache_dir: Optional pipeline transformer cache path.
        horizon: Number of forecast steps (default ``1``; use ``6`` for ``t..t+5``).

    Returns:
        Ordered mapping from model name to unfitted ``Pipeline``.

    Raises:
        ValueError: If ``horizon < 1``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}.")

    cfg = models_cfg or ModelsConfig()
    hgb_base = HistGradientBoostingRegressor(
        loss=cfg.hist_gradient_boosting.loss,
        learning_rate=cfg.hist_gradient_boosting.learning_rate,
        max_iter=cfg.hist_gradient_boosting.max_iter,
        max_leaf_nodes=cfg.hist_gradient_boosting.max_leaf_nodes,
        min_samples_leaf=cfg.hist_gradient_boosting.min_samples_leaf,
        l2_regularization=cfg.hist_gradient_boosting.l2_regularization,
        early_stopping=cfg.hist_gradient_boosting.early_stopping,
        random_state=random_state,
    )
    hgb_estimator: Any = MultiOutputRegressor(hgb_base, n_jobs=-1) if horizon > 1 else hgb_base

    return {
        "DummyMean": make_tabular_model_pipeline(DummyRegressor(strategy="mean"), cache_dir=cache_dir),
        "Ridge": make_tabular_model_pipeline(Ridge(alpha=cfg.ridge.alpha), cache_dir=cache_dir),
        "DecisionTree": make_tabular_model_pipeline(
            DecisionTreeRegressor(
                max_depth=cfg.decision_tree.max_depth,
                min_samples_leaf=cfg.decision_tree.min_samples_leaf,
                random_state=random_state,
            ),
            cache_dir=cache_dir,
        ),
        "RandomForest": make_tabular_model_pipeline(
            RandomForestRegressor(
                n_estimators=cfg.random_forest.n_estimators,
                max_depth=cfg.random_forest.max_depth,
                min_samples_leaf=cfg.random_forest.min_samples_leaf,
                max_features=cfg.random_forest.max_features,
                n_jobs=cfg.random_forest.n_jobs,
                random_state=random_state,
            ),
            cache_dir=cache_dir,
        ),
        "HistGradientBoosting": make_tabular_model_pipeline(hgb_estimator, cache_dir=cache_dir),
    }


def classify_epa_category(pm25_ugm3: float, epa_cfg: EpaConfig | None = None) -> str:
    """Maps a single PM2.5 concentration (``µg/m³``) to its 6-class US EPA category label.

    Args:
        pm25_ugm3: Non-negative PM2.5 concentration in ``µg/m³``.
        epa_cfg: Optional EPA threshold and bin configuration.

    Returns:
        Human-readable EPA category string (e.g. ``"6. Berbahaya"``).
    """
    cfg = epa_cfg or EpaConfig()
    clipped = max(0.0, float(pm25_ugm3))
    binned = pd.cut([clipped], bins=cfg.bins, labels=cfg.labels)
    return str(binned[0])


def is_unhealthy_alert(pm25_ugm3: float, epa_cfg: EpaConfig | None = None) -> bool:
    """Determines whether a PM2.5 concentration triggers the public early-warning alarm.

    Args:
        pm25_ugm3: Predicted or actual PM2.5 concentration in ``µg/m³``.
        epa_cfg: Optional EPA threshold configuration.

    Returns:
        ``True`` when concentration strictly exceeds ``unhealthy_threshold`` (default ``150.0``).
    """
    cfg = epa_cfg or EpaConfig()
    return bool(float(pm25_ugm3) > cfg.unhealthy_threshold)


def build_blind_train_only_pipeline(model_name: str, random_state: int = 42) -> Pipeline:
    """Builds an unfitted scikit-learn Pipeline for pure Train-only blind forecasting.

    Designed for deterministic calendar-only features (no lag sensor readings from Test).

    Args:
        model_name: Base architecture name (``HistGradientBoosting``, ``RandomForest``,
            ``Ridge``, or ``DecisionTree``).
        random_state: Deterministic random seed.

    Returns:
        Unfitted ``sklearn.pipeline.Pipeline`` ready to fit strictly on Train (2010–2012).

    Raises:
        ValueError: If ``model_name`` is not a supported blind tabular architecture.
    """
    estimators: dict[str, Any] = {
        "Ridge": Ridge(alpha=1.0),
        "DecisionTree": DecisionTreeRegressor(
            max_depth=6,
            min_samples_leaf=50,
            random_state=random_state,
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=20,
            n_jobs=-1,
            random_state=random_state,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=random_state,
        ),
    }
    if model_name not in estimators:
        raise ValueError(f"Model blind Train-only tidak dikenal: {model_name}")
    return make_tabular_model_pipeline(estimators[model_name])
