"""Classical ML layer: gradient-boosted direction classifier per ticker,
with walk-forward validation, probability calibration and model persistence.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from .features import FEATURE_COLUMNS, build_features, make_target

log = logging.getLogger(__name__)


@dataclass
class MagnitudeBundle:
    """Quantile-regression head: predicts the q-th percentile of the forward
    return over the book's horizon. Used for target-price exits (owner use
    case: "sell at or before $[highest likely value]" — deliberately a
    conservative quantile, NOT a predicted maximum)."""
    pipeline: Pipeline
    feature_columns: list[str]
    quantile: float
    trained_at: str
    metrics: dict

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "MagnitudeBundle":
        return joblib.load(path)


@dataclass
class ModelBundle:
    pipeline: Pipeline
    feature_columns: list[str]
    trained_at: str
    metrics: dict
    magnitude: "MagnitudeBundle | None" = None
    # Horizon anti-corruption stamp: the classifier predicts P(up within
    # horizon); serving a model trained at horizon X under book horizon Y
    # would silently predict the wrong label. The pipeline forces a retrain
    # on mismatch. Pre-stamp bundles load with this = None (getattr-safe).
    horizon_days: int | None = None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "ModelBundle":
        return joblib.load(path)


def _make_model(n_estimators: int) -> Pipeline:
    base = HistGradientBoostingClassifier(
        max_iter=n_estimators,
        max_depth=4,
        learning_rate=0.05,
        l2_regularization=1.0,
        random_state=42,
    )
    # sigmoid calibration on held-out fold; isotonic would overfit small data
    cal = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("clf", cal)])


def _make_magnitude_model(n_estimators: int, quantile: float) -> Pipeline:
    """Quantile-regression head (forward-return percentile)."""
    reg = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        max_iter=n_estimators,
        max_depth=4,
        learning_rate=0.05,
        l2_regularization=1.0,
        random_state=42,
    )
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("reg", reg)])


def make_forward_return_target(close: pd.Series, horizon_days: int) -> pd.Series:
    """Forward return over the horizon: close[t+h]/close[t] - 1, NaN where
    the future close doesn't exist yet (same causal convention as make_target)."""
    fwd = close.shift(-horizon_days)
    return fwd / close - 1.0


def train_magnitude_model(df: pd.DataFrame, cfg, ticker: str,
                          horizon: int | None = None) -> MagnitudeBundle | None:
    """Train the forward-return quantile head. Returns None on insufficient
    history (same guard as the classifier)."""
    min_rows = cfg.get("ml.min_train_rows", 300)
    horizon = horizon if horizon is not None else int(cfg.get("ml.horizon_days", 21))
    quantile = float(cfg.get("ml.target_quantile", 0.75))
    quantile = min(0.95, max(0.5, quantile))

    if len(df) < min_rows:
        return None
    feats = build_features(df)
    target = make_forward_return_target(df["Close"].astype(float), horizon)
    X = feats[FEATURE_COLUMNS]
    y = target

    valid = y.notna()
    Xv, yv = X[valid], y[valid]
    if len(Xv) < min_rows:
        return None

    test_frac = float(cfg.get("ml.test_size", 0.2))
    split = int(len(Xv) * (1 - test_frac))
    pipe = _make_magnitude_model(int(cfg.get("ml.n_estimators", 400)), quantile)
    pipe.fit(Xv.iloc[:split], yv.iloc[:split])

    metrics: dict = {}
    if len(yv.iloc[split:]) > 30:
        pred = pipe.predict(Xv.iloc[split:])
        actual = yv.iloc[split:].values
        # Quantile-coverage check: the fraction of realized returns at or below
        # the prediction should approximate the quantile if calibrated.
        coverage = float((actual <= pred).mean())
        metrics = {
            "val_rows": int(len(actual)),
            "quantile": quantile,
            "coverage": round(coverage, 4),          # want ≈ quantile
            "mae": round(float(np.mean(np.abs(actual - pred))), 4),
            "pred_median": round(float(np.median(pred)), 4),
        }
        log.info("%s magnitude validation metrics: %s", ticker, metrics)

    pipe.fit(Xv, yv)  # refit on all labeled data for production use
    return MagnitudeBundle(
        pipeline=pipe,
        feature_columns=FEATURE_COLUMNS,
        quantile=quantile,
        trained_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        metrics=metrics,
    )


def train_ticker_model(df: pd.DataFrame, cfg, ticker: str,
                       horizon: int | None = None) -> ModelBundle | None:
    """Train on all data, validating chronologically on the tail.

    Returns None when there is insufficient history. When the config enables
    the magnitude head (``ml.target_quantile``), a quantile-regression head
    is trained alongside and attached to the bundle.
    """
    min_rows = cfg.get("ml.min_train_rows", 300)
    horizon = horizon if horizon is not None else int(cfg.get("ml.horizon_days", 21))
    if len(df) < min_rows:
        log.warning("%s: only %d rows, skipping training", ticker, len(df))
        return None

    feats = build_features(df)
    target = make_target(df["Close"], horizon)
    X = feats[FEATURE_COLUMNS]
    y = target

    valid = y.notna()
    Xv, yv = X[valid], y[valid]
    if len(Xv) < min_rows:
        log.warning("%s: only %d labeled rows, skipping training", ticker, len(Xv))
        return None

    test_frac = float(cfg.get("ml.test_size", 0.2))
    split = int(len(Xv) * (1 - test_frac))
    X_tr, y_tr = Xv.iloc[:split], yv.iloc[:split]
    X_te, y_te = Xv.iloc[split:], yv.iloc[split:]

    pipe = _make_model(int(cfg.get("ml.n_estimators", 400)))
    pipe.fit(X_tr, y_tr)

    metrics: dict = {}
    if len(y_te) > 30 and y_te.nunique() == 2:
        proba = pipe.predict_proba(X_te)[:, 1]
        metrics = {
            "val_rows": int(len(y_te)),
            "brier": round(float(brier_score_loss(y_te, proba)), 4),
            "logloss": round(float(log_loss(y_te, proba, labels=[0, 1])), 4),
            "auc": round(float(roc_auc_score(y_te, proba)), 4),
            "hitrate": round(float(((proba >= 0.5) == (y_te == 1)).mean()), 4),
        }
        log.info("%s validation metrics: %s", ticker, metrics)

    # Refit on ALL labeled data for production use.
    pipe.fit(Xv, yv)
    mag = None
    if cfg.get("ml.target_quantile", None) is not None:
        mag = train_magnitude_model(df, cfg, ticker, horizon=horizon)
    bundle = ModelBundle(
        pipeline=pipe,
        feature_columns=FEATURE_COLUMNS,
        trained_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        metrics=metrics,
        magnitude=mag,
        horizon_days=int(horizon),
    )
    return bundle


def predict_forward_return(mag: MagnitudeBundle, df: pd.DataFrame) -> float:
    """Predicted q-th-percentile forward return over the horizon for the
    latest bar (0.05 means +5%). Returns 0.0 if the frame is too short."""
    if df is None or len(df) < 30:
        return 0.0
    feats = build_features(df)
    X = feats[mag.feature_columns]
    pred = float(mag.pipeline.predict(X)[-1])
    if not np.isfinite(pred):
        return 0.0
    return pred


def bundle_metrics(bundle: ModelBundle) -> dict:
    """Flatten a bundle's validation metrics (binary head + magnitude head)
    into one JSON-safe dict for the ledger's model_runs audit trail."""
    metrics = dict(bundle.metrics or {})
    if bundle.magnitude is not None:
        metrics["magnitude"] = dict(bundle.magnitude.metrics or {})
    return metrics


def predict_up_probability(bundle: ModelBundle, df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Return P(up within horizon) for the latest bar, plus the full
    probability series (for backtests/reports)."""
    feats = build_features(df)
    X = feats[bundle.feature_columns]
    proba = bundle.pipeline.predict_proba(X)[:, 1]
    series = pd.Series(proba, index=df.index, name="p_up")
    return float(series.iloc[-1]), series