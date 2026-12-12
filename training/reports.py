"""Расчёт метрик и формирование отчётов об обучении."""

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

from training.data import CLASS_IDS, CLASS_NAMES, RANDOM_STATE

logger = logging.getLogger(__name__)


def _calculate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    report = classification_report(
        y_true,
        y_pred,
        labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in CLASS_NAMES
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASS_IDS).tolist(),
    }


def _evaluate_model(
    name: str,
    split_name: str,
    pipeline: Pipeline,
    X: pd.Series,
    y: pd.Series,
) -> dict:
    metrics = _calculate_metrics(y, pipeline.predict(X))
    _log_metrics(name, split_name, metrics)
    return metrics


def _log_metrics(name: str, split_name: str, metrics: dict) -> None:
    logger.info(
        "%s / %s: accuracy=%.4f, macro-F1=%.4f",
        name,
        split_name,
        metrics["accuracy"],
        metrics["macro_f1"],
    )
    for label, scores in metrics["per_class"].items():
        logger.info(
            "  %s: precision=%.4f, recall=%.4f, F1=%.4f",
            label,
            scores["precision"],
            scores["recall"],
            scores["f1"],
        )
    logger.info("  Матрица ошибок (строки — истинный, столбцы — предсказанный класс):")
    logger.info("%s", metrics["confusion_matrix"])


def _test_set_fingerprint(X_test: pd.Series, y_test: pd.Series) -> str:
    rows = sorted(
        (str(text), int(label))
        for text, label in zip(X_test.tolist(), y_test.tolist(), strict=True)
    )
    return hashlib.sha256(
        json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _save_final_report(
    selections: dict,
    test_comparison: dict,
    X_test: pd.Series,
    y_test: pd.Series,
    report_path: Path = Path("models/final_metrics.json"),
) -> Path:
    test_fingerprint = _test_set_fingerprint(X_test, y_test)
    report = {
        "dataset": "ai-forever/ru-reviews-classification",
        "split": {
            "train": 0.7,
            "validation": 0.15,
            "test": 0.15,
            "random_state": RANDOM_STATE,
            "deduplicated_by": "clean_text",
            "final_fit_uses": "train+validation",
        },
        "test_fingerprint_sha256": test_fingerprint,
        "validation_selection": selections,
        "test_comparison": test_comparison,
    }
    if report_path.exists():
        existing_report = json.loads(report_path.read_text(encoding="utf-8"))
        if existing_report.get("test_fingerprint_sha256") != test_fingerprint:
            report_path = report_path.with_name(
                f"{report_path.stem}_{test_fingerprint[:8]}{report_path.suffix}"
            )

    if report_path.exists():
        existing_report = json.loads(report_path.read_text(encoding="utf-8"))
        if existing_report.get("test_fingerprint_sha256") != test_fingerprint:
            raise ValueError(
                f"Существующий отчёт {report_path} относится к другому test split; "
                "он сохранён без перезаписи."
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    logger.info("Итоговый отчёт сохранён: %s", report_path)
    return report_path
