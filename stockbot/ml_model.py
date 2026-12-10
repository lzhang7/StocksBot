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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from .features import FEATURE_COLUMNS, build_features, make_target

log = logging.getLogger(__name__)


@dataclass
class ModelBundle:
    pipeline: Pipeline
    feature_columns: list[str]
    trained_at: str
    metrics: dict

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


def train_ticker_model(df: pd.DataFrame, cfg, ticker: str) -> ModelBundle | None:
    """Train on all data, validating chronologically on the tail.

    Returns None when there is insufficient history.
    """
    min_rows = cfg.get("ml.min_train_rows", 300)
    horizon = int(cfg.get("ml.horizon_days", 5))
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
    bundle = ModelBundle(
        pipeline=pipe,
        feature_columns=FEATURE_COLUMNS,
        trained_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        metrics=metrics,
    )
    return bundle


def predict_up_probability(bundle: ModelBundle, df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Return P(up within horizon) for the latest bar, plus the full
    probability series (for backtests/reports)."""
    feats = build_features(df)
    X = feats[bundle.feature_columns]
    proba = bundle.pipeline.predict_proba(X)[:, 1]
    series = pd.Series(proba, index=df.index, name="p_up")
    return float(series.iloc[-1]), series