"""Подготовка данных для обучения моделей."""

import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from src.labels import LABEL_TO_ID, LABELS
from src.preprocessing import clean_text

logger = logging.getLogger(__name__)

CLASS_IDS = tuple(sorted(LABELS))
CLASS_NAMES = tuple(LABELS[class_id] for class_id in CLASS_IDS)
RANDOM_STATE = 42


def _validate_and_prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Проверяет метки и тексты, выводит баланс и сведения о дубликатах."""
    required_columns = {"text", "sentiment"}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"В датасете отсутствуют колонки: {sorted(missing_columns)}")

    df = df[["text", "sentiment"]].copy()
    labels = df["sentiment"].astype("string").str.strip().str.lower()
    invalid_labels = labels.isna() | ~labels.isin(LABEL_TO_ID)
    if invalid_labels.any():
        values = df.loc[invalid_labels, "sentiment"].drop_duplicates().tolist()
        raise ValueError(f"Неизвестные или пустые метки тональности: {values}")
    df["sentiment"] = labels

    invalid_text_types = df["text"].notna() & ~df["text"].map(
        lambda value: isinstance(value, str)
    )
    if invalid_text_types.any():
        raise ValueError(
            "В колонке text обнаружены значения, которые не являются строками."
        )

    df["clean_text"] = df["text"].map(clean_text)
    empty_texts = df["clean_text"].eq("")
    if empty_texts.any():
        logger.info(
            "Удалены строки с пустым или отсутствующим текстом: %s",
            empty_texts.sum(),
        )
        df = df.loc[~empty_texts].copy()
    if df.empty:
        raise ValueError(
            "После удаления пустых текстов в датасете не осталось примеров."
        )

    duplicate_rows = df["text"].duplicated(keep=False)
    duplicate_groups = int(df.loc[duplicate_rows, "text"].nunique())
    duplicate_row_count = int(duplicate_rows.sum())
    logger.info(
        "Точные дубликаты текстов — групп: %s; строк в этих группах: %s.",
        duplicate_groups,
        duplicate_row_count,
    )
    if duplicate_groups:
        conflicting_groups = (
            df.loc[duplicate_rows].groupby("text")["sentiment"].nunique().gt(1).sum()
        )
        if conflicting_groups:
            logger.info(
                "Группы одинаковых текстов с разными метками: %s.",
                conflicting_groups,
            )

    class_counts = df["sentiment"].value_counts().reindex(LABEL_TO_ID, fill_value=0)
    logger.info(
        "Распределение классов: %s",
        ", ".join(f"{label}={class_counts[label]}" for label in LABEL_TO_ID),
    )
    df["sentiment"] = df["sentiment"].map(LABEL_TO_ID).astype(int)
    return df


def _deduplicate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Убирает повторы model-input и исключает противоречивую разметку."""
    label_counts = df.groupby("clean_text")["sentiment"].nunique()
    conflicting_groups = label_counts[label_counts > 1]
    if not conflicting_groups.empty:
        conflicting_rows = df["clean_text"].isin(conflicting_groups.index)
        logger.info(
            "Группы с конфликтующими метками удалены: %s; строк исключено: %s.",
            len(conflicting_groups),
            int(conflicting_rows.sum()),
        )
        df = df.loc[~conflicting_rows].copy()

    duplicates = df["clean_text"].duplicated(keep="first")
    duplicate_count = int(duplicates.sum())
    if duplicate_count:
        logger.info(
            "Удалены повторные очищенные тексты до разделения: %s.",
            duplicate_count,
        )
        df = df.loc[~duplicates].copy()
    return df


def _split_dataset(df: pd.DataFrame) -> tuple:
    """Дедуплицирует и делит данные на train/validation/test в пропорции 70/15/15."""
    df = _deduplicate_dataset(df)
    class_counts = df["sentiment"].value_counts().reindex(CLASS_IDS, fill_value=0)
    logger.info(
        "Баланс классов после дедупликации: %s",
        ", ".join(
            f"{CLASS_NAMES[class_id]}={class_counts[class_id]}"
            for class_id in CLASS_IDS
        ),
    )

    if (class_counts < 6).any():
        insufficient_classes = {
            CLASS_NAMES[class_id]: int(count)
            for class_id, count in class_counts.items()
            if count < 6
        }
        raise ValueError(
            "Для stratified train/validation/test нужно не менее 6 уникальных "
            f"примеров каждого класса; найдено: {insufficient_classes}."
        )

    X_train, X_temporary, y_train, y_temporary = train_test_split(
        df["clean_text"],
        df["sentiment"],
        test_size=0.3,
        random_state=RANDOM_STATE,
        stratify=df["sentiment"],
    )
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_temporary,
        y_temporary,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=y_temporary,
    )

    feature_splits = (X_train, X_validation, X_test)
    all_features = [text for split in feature_splits for text in split]
    if len(all_features) != len(set(all_features)):
        raise RuntimeError("Обнаружено пересечение текстов между частями датасета.")

    expected_classes = set(CLASS_IDS)
    label_splits = (y_train, y_validation, y_test)
    for split_name, labels in zip(
        ("train", "validation", "test"), label_splits, strict=True
    ):
        if set(labels.unique()) != expected_classes:
            raise RuntimeError(f"В части {split_name} отсутствует один из классов.")

    logger.info(
        "Размеры частей: train=%s, validation=%s, test=%s.",
        len(X_train),
        len(X_validation),
        len(X_test),
    )
    return X_train, X_validation, X_test, y_train, y_validation, y_test


def prepare_data() -> tuple:
    """Загружает, проверяет и делит датасет на train/validation/test."""
    from datasets import load_dataset

    dataset = load_dataset("ai-forever/ru-reviews-classification")
    df = pd.DataFrame(dataset["train"])
    df = df.rename(columns={"label_text": "sentiment"})
    df = _validate_and_prepare_dataset(df)
    return _split_dataset(df)
