"""Единое соответствие классов тональности и числовых меток."""

LABEL_TO_ID = {
    "negative": 0,
    "neutral": 1,
    "positive": 2,
}
LABELS = {class_id: label for label, class_id in LABEL_TO_ID.items()}
