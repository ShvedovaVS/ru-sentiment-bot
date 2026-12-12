"""Обучение моделей и сохранение в models/."""

import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from src.config import settings
from training.data import RANDOM_STATE, prepare_data
from training.reports import (
    _calculate_metrics,
    _evaluate_model,
    _log_metrics,
    _save_final_report,
)

logger = logging.getLogger(__name__)

FEATURE_CONFIGS = (
    {"features": "word", "word_min_df": 1, "word_max_features": 50_000},
    {"features": "word", "word_min_df": 2, "word_max_features": 100_000},
    {
        "features": "word+char",
        "word_min_df": 1,
        "word_max_features": 50_000,
        "char_min_df": 2,
        "char_max_features": 100_000,
    },
    {
        "features": "word+char",
        "word_min_df": 2,
        "word_max_features": 100_000,
        "char_min_df": 3,
        "char_max_features": 150_000,
    },
)
MODEL_PARAMETER_VALUES = {
    "LogisticRegression": (1.0, 0.5, 2.0),
    "MultinomialNB": (1.0, 0.5, 2.0),
}


def _build_vectorizer(
    model_name: str, config: dict
) -> TfidfVectorizer | CountVectorizer | FeatureUnion:
    vectorizer_type = (
        TfidfVectorizer if model_name == "LogisticRegression" else CountVectorizer
    )
    word_vectorizer = vectorizer_type(
        max_features=config["word_max_features"],
        min_df=config["word_min_df"],
        ngram_range=(1, 2),
    )
    if config["features"] == "word":
        return word_vectorizer

    char_vectorizer = vectorizer_type(
        analyzer="char_wb",
        binary=model_name == "MultinomialNB",
        max_features=config["char_max_features"],
        min_df=config["char_min_df"],
        ngram_range=(3, 5),
    )
    char_weight = 0.2 if model_name == "MultinomialNB" else 0.5
    return FeatureUnion(
        [("word", word_vectorizer), ("char", char_vectorizer)],
        transformer_weights={"word": 1.0, "char": char_weight},
    )


def _build_estimator(
    model_name: str, config: dict
) -> LogisticRegression | MultinomialNB:
    if model_name == "LogisticRegression":
        return LogisticRegression(
            C=config["C"], max_iter=500, random_state=RANDOM_STATE
        )
    if model_name == "MultinomialNB":
        return MultinomialNB(alpha=config["alpha"])
    raise ValueError(f"Неизвестная модель для подбора: {model_name}")


def _build_pipeline(model_name: str, config: dict) -> Pipeline:
    return Pipeline(
        [
            ("features", _build_vectorizer(model_name, config)),
            ("model", _build_estimator(model_name, config)),
        ]
    )


def _tune_model(
    model_name: str,
    X_train: pd.Series,
    y_train: pd.Series,
    X_validation: pd.Series,
    y_validation: pd.Series,
) -> tuple[dict | None, dict | None, list[dict]]:
    """Выбирает признаки и параметры только по validation macro-F1."""
    parameter_name = {"LogisticRegression": "C", "MultinomialNB": "alpha"}.get(
        model_name
    )
    if parameter_name is None:
        raise ValueError(f"Неизвестная модель для подбора: {model_name}")

    best_config = None
    best_metrics = None
    candidate_results = []
    candidate_number = 0
    total_candidates = len(FEATURE_CONFIGS) * len(MODEL_PARAMETER_VALUES[model_name])

    for feature_config in FEATURE_CONFIGS:
        vectorizer = _build_vectorizer(model_name, feature_config)
        train_features = vectorizer.fit_transform(X_train)
        validation_features = vectorizer.transform(X_validation)

        for parameter_value in MODEL_PARAMETER_VALUES[model_name]:
            config = {**feature_config, parameter_name: parameter_value}
            estimator = _build_estimator(model_name, config)
            estimator.fit(train_features, y_train)
            metrics = _calculate_metrics(
                y_validation, estimator.predict(validation_features)
            )
            candidate_results.append({"config": config, "validation": metrics})
            candidate_number += 1
            logger.info(
                "%s validation %s/%s: %s, macro-F1=%.4f",
                model_name,
                candidate_number,
                total_candidates,
                config,
                metrics["macro_f1"],
            )
            if best_metrics is None or metrics["macro_f1"] > best_metrics["macro_f1"]:
                best_config = config
                best_metrics = metrics

    _log_metrics(f"{model_name} selected", "validation", best_metrics)
    return best_config, best_metrics, candidate_results


def _fit_test_comparison(
    model_name: str,
    variant_name: str,
    config: dict,
    X_train: pd.Series,
    y_train: pd.Series,
    X_test: pd.Series,
    y_test: pd.Series,
    model_path: Path | None = None,
) -> dict:
    pipeline = _build_pipeline(model_name, config)
    pipeline.fit(X_train, y_train)
    metrics = _evaluate_model(
        f"{model_name} {variant_name}", "test", pipeline, X_test, y_test
    )
    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_path)
        logger.info("Модель сохранена: %s", model_path)
    return metrics


def train() -> None:
    """Подбирает настройки по validation и сравнивает модели на test."""
    logger.info("Загрузка и подготовка данных...")
    X_train, X_validation, X_test, y_train, y_validation, y_test = prepare_data()

    selections = {}
    selected_configs = {}
    for model_name in ("LogisticRegression", "MultinomialNB"):
        logger.info("Подбор настроек %s по validation...", model_name)
        config, validation_metrics, candidates = _tune_model(
            model_name, X_train, y_train, X_validation, y_validation
        )
        selected_configs[model_name] = config
        selections[model_name] = {
            "selected_config": config,
            "selected_validation_metrics": validation_metrics,
            "candidates": candidates,
        }

    X_train_validation = pd.concat([X_train, X_validation])
    y_train_validation = pd.concat([y_train, y_validation])
    test_comparison = {}
    for model_name, model_path in (
        ("LogisticRegression", Path(settings.model_path)),
        ("MultinomialNB", Path(settings.model_path_nb)),
    ):
        parameter_name = "C" if model_name == "LogisticRegression" else "alpha"
        baseline_config = {**FEATURE_CONFIGS[0], parameter_name: 1.0}
        baseline_metrics = _fit_test_comparison(
            model_name,
            "baseline refit",
            baseline_config,
            X_train_validation,
            y_train_validation,
            X_test,
            y_test,
        )
        selected_metrics = _fit_test_comparison(
            model_name,
            "selected",
            selected_configs[model_name],
            X_train_validation,
            y_train_validation,
            X_test,
            y_test,
            model_path,
        )
        test_comparison[model_name] = {
            "baseline_refit": baseline_metrics,
            "selected": selected_metrics,
        }

    _save_final_report(selections, test_comparison, X_test, y_test)

    logger.info("Все модели обучены!")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )
    train()
