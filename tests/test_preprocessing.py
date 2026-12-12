"""Tests for src.preprocessing."""

from typing import Any

import pytest

from src.preprocessing import clean_text, validate_text


class TestCleanText:
    """Тесты функции clean_text."""

    @pytest.mark.parametrize("text", ["", None, 123, []])
    def test_returns_empty_for_invalid_input(
        self, text: str | None | int | list[Any]
    ) -> None:
        """Проверка возврата пустой строки для невалидных входных данных."""
        assert clean_text(text) == ""

    @pytest.mark.parametrize(
        "text, expected",
        [
            ("Hello\u200bWorld\u200c\ufeff\u2060", "HelloWorld"),
            ("Ｈｅｌｌｏ", "Hello"),
            ("Hello    world\t\ttest\nline", "Hello world test line"),
            ("   Hello world   ", "Hello world"),
            ("Привет, мир!", "Привет, мир!"),
            ("Hello 8", "Hello 8"),
            ("Привет! 👨‍👩‍👧", "Привет! 👨‍👩‍👧"),
            ("Check http://example.com and https://test.org", "Check and"),
        ],
    )
    def test_cleans_text_correctly(self, text: str, expected: str) -> None:
        """Проверка корректной очистки текста от спецсимволов, пробелов, ссылок."""
        assert clean_text(text) == expected


class TestValidateText:
    """Тесты функции validate_text."""

    @pytest.mark.parametrize(
        "text, kwargs, expected",
        [
            # basic behaviour
            ("", {}, None),
            ("   ", {}, None),
            ("   \t\n", {}, None),
            ("Hello", {}, "Hello"),
            ("  Hello    world  ", {}, "Hello world"),
            ("Check http://example.com out 999", {}, "Check out 999"),
            ("Hello world", {"min_words": 3}, None),
            ("Привет это ТЕСТ", {"min_words": 3}, "Привет это ТЕСТ"),
            ("word" * 1000, {}, "word" * 1000),
            # word signal
            ("a", {}, None),
            ("a b c", {}, None),
            ("ab", {}, "ab"),
            ("a bc", {"min_words": 2}, "a bc"),
            ("!!!", {}, None),
            ("123", {}, None),
            ("!!! a 123", {}, None),
            ("!!! ab 123", {}, "!!! ab 123"),
            # emoji
            ("😊", {}, None),
            ("a 😊", {}, None),
            ("Привет 😊", {}, "Привет 😊"),
        ],
    )
    def test_validates_text_behavior(
        self, text: str, kwargs: dict[str, int], expected: str | None
    ) -> None:
        """Проверка валидации текста с разными параметрами."""
        assert validate_text(text, **kwargs) == expected
