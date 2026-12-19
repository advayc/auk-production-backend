"""Literal transcript spans constrained to complete words."""
import re
import unicodedata


def _word_character(char: str) -> bool:
    return bool(char and (char.isalnum() or char in "'’" or
                          unicodedata.category(char).startswith("M")))


def phrase_spans(text: str, phrase: str) -> list[tuple[int, int]]:
    """Find exact literal phrases, not substrings embedded in other words.

    Keep the original spelling/case and punctuation, since the checked
    transcript is the authority; preserve character offsets for replacement.
    """
    if not isinstance(text, str) or not isinstance(phrase, str) or not phrase.strip():
        return []
    spans = []
    start = 0
    while (i := text.find(phrase, start)) != -1:
        j = i + len(phrase)
        start = i + 1  # count overlapping phrase occurrences as ambiguous
        if i and _word_character(phrase[0]) and _word_character(text[i - 1]):
            continue
        if j < len(text) and _word_character(phrase[-1]) and _word_character(text[j]):
            continue
        spans.append((i, j))
    return spans


def replace_span(text: str, span: tuple[int, int], replacement: str) -> str:
    start, end = span
    return text[:start] + replacement + text[end:]
