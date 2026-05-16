"""Gradient-boosted probability of default model training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from .preprocess import build_preprocessor
from .utils import FEATURE_IMPORTANCE_PATH, MODEL_PATH, RANDOM_SEED, clean_feature_name


@dataclass(frozen=True)
class TrainingResult:
    """Model training output bundle."""

    pipeline: Pipeline
    model_type: str
    cv_auc_scores: list[float]
    feature_importance: pd.DataFrame


def _build_classifier(y_train: pd.Series, seed: int = RANDOM_SEED) -> tuple[Any, str]:
    """Use XGBoost when available; otherwise fall back to sklearn boosting."""
    class_counts = y_train.value_counts().to_dict()
    positive = max(class_counts.get(1, 1), 1)
    negative = max(class_counts.get(0, 1), 1)
    scale_pos_weight = float(np.sqrt(negative / positive))

    try:
        from xgboost import XGBClassifier

        classifier = XGBClassifier(
            n_estimators=360,
            max_depth=3,
            learning_rate=0.035,
            subsample=0.86,
            colsample_bytree=0.88,
            min_child_weight=8,
            reg_lambda=2.5,
            reg_alpha=0.05,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
            scale_pos_weight=scale_pos_weight,
        )
        return classifier, "XGBoost XGBClassifier"
    except Exception:
        classifier = GradientBoostingClassifier(
            n_estimators=275,
            learning_rate=0.040,
            max_depth=3,
            min_samples_leaf=35,
            subsample=0.86,
            random_state=seed,
        )
        return classifier, "sklearn GradientBoostingClassifier"


def _extract_feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    """Extract and normalize feature importance values from the fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["model"]
    feature_names = [clean_feature_name(name) for name in preprocessor.get_feature_names_out()]

    if hasattr(classifier, "feature_importances_"):
        importances = np.asarray(classifier.feature_importances_, dtype=float)
    else:
        importances = np.zeros(len(feature_names), dtype=float)

    if importances.sum() > 0:
        importances = importances / importances.sum()

    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importances,
        }
    ).sort_values("importance", ascending=False)
    importance["rank"] = np.arange(1, len(importance) + 1)
    return importance[["rank", "feature", "importance"]]


def train_credit_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_path: Path = MODEL_PATH,
    feature_importance_path: Path = FEATURE_IMPORTANCE_PATH,
    seed: int = RANDOM_SEED,
) -> TrainingResult:
    """Train the gradient-boosted PD model and save model artifacts."""
    classifier, model_type = _build_classifier(y_train, seed=seed)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", classifier),
        ]
    )

    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    cv_auc_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
    )

    pipeline.fit(X_train, y_train)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    feature_importance = _extract_feature_importance(pipeline)
    feature_importance_path.parent.mkdir(parents=True, exist_ok=True)
    feature_importance.to_csv(feature_importance_path, index=False)

    return TrainingResult(
        pipeline=pipeline,
        model_type=model_type,
        cv_auc_scores=[float(score) for score in cv_auc_scores],
        feature_importance=feature_importance,
    )
