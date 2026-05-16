"""Model evaluation utilities for the credit PD model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from .utils import METRICS_PATH, OUTPUT_DIR, PREDICTIONS_PATH, save_json


def _best_f1_threshold(y_true: pd.Series, predicted_pd: np.ndarray) -> float:
    """Choose a practical threshold from the precision-recall curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, predicted_pd)
    if len(thresholds) == 0:
        return 0.50
    f1_values = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.nanargmax(f1_values))])


def _save_roc_curve(y_true: pd.Series, predicted_pd: np.ndarray, output_dir: Path) -> str | None:
    """Save a ROC curve plot if matplotlib is available."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fpr, tpr, _ = roc_curve(y_true, predicted_pd)
        auc = roc_auc_score(y_true, predicted_pd)
        path = output_dir / "roc_curve.png"
        plt.figure(figsize=(7.2, 5.2))
        plt.plot(fpr, tpr, label=f"ROC AUC = {auc:.3f}", color="#1f77b4", linewidth=2.2)
        plt.plot([0, 1], [0, 1], linestyle="--", color="#7f7f7f", linewidth=1.1)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Credit Default Model ROC Curve")
        plt.legend(loc="lower right")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
        return str(path)
    except Exception:
        return None


def _save_calibration_curve(y_true: pd.Series, predicted_pd: np.ndarray, output_dir: Path) -> str | None:
    """Save a calibration curve plot if matplotlib is available."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        observed, predicted = calibration_curve(y_true, predicted_pd, n_bins=10, strategy="quantile")
        path = output_dir / "calibration_curve.png"
        plt.figure(figsize=(7.2, 5.2))
        plt.plot(predicted, observed, marker="o", color="#2ca02c", linewidth=2.0)
        plt.plot([0, 1], [0, 1], linestyle="--", color="#7f7f7f", linewidth=1.1)
        plt.xlabel("Mean Predicted PD")
        plt.ylabel("Observed Default Rate")
        plt.title("PD Calibration Curve")
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
        return str(path)
    except Exception:
        return None


def evaluate_credit_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_context: pd.DataFrame,
    model_type: str,
    cv_auc_scores: list[float],
    metrics_path: Path = METRICS_PATH,
    predictions_path: Path = PREDICTIONS_PATH,
    output_dir: Path = OUTPUT_DIR,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate the fitted PD model and persist metrics and predictions."""
    predicted_pd = pipeline.predict_proba(X_test)[:, 1]
    threshold = _best_f1_threshold(y_test, predicted_pd)
    predicted_class = (predicted_pd >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, predicted_class, labels=[0, 1]).ravel()
    metrics: dict[str, Any] = {
        "model_type": model_type,
        "test_observations": int(len(y_test)),
        "test_default_rate": float(np.mean(y_test)),
        "roc_auc": float(roc_auc_score(y_test, predicted_pd)),
        "precision": float(precision_score(y_test, predicted_class, zero_division=0)),
        "recall": float(recall_score(y_test, predicted_class, zero_division=0)),
        "f1_score": float(f1_score(y_test, predicted_class, zero_division=0)),
        "brier_score": float(brier_score_loss(y_test, predicted_pd)),
        "classification_threshold": threshold,
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "cv_auc_mean": float(np.mean(cv_auc_scores)),
        "cv_auc_std": float(np.std(cv_auc_scores)),
        "cv_auc_scores": [float(score) for score in cv_auc_scores],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics["roc_curve_path"] = _save_roc_curve(y_test, predicted_pd, output_dir)
    metrics["calibration_curve_path"] = _save_calibration_curve(y_test, predicted_pd, output_dir)
    save_json(metrics, metrics_path)

    predictions = test_context.copy()
    predictions["actual_default"] = y_test.to_numpy()
    predictions["predicted_pd"] = predicted_pd
    predictions["predicted_default"] = predicted_class
    predictions["classification_threshold"] = threshold
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(predictions_path, index=False)

    return metrics, predicted_pd
