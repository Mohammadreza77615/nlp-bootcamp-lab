"""Persian text normalization adapted from the original notebook."""

import re

from hazm import Normalizer, stopwords_list

_NORMALIZER = Normalizer()
_NEGATION_WORDS = {"نه", "نیست", "نبود", "نیستند", "نشد", "نکن", "نکنید"}
_STOPWORDS = set(stopwords_list()) - _NEGATION_WORDS
_PERSIAN = re.compile(r"[\u0600-\u06FF\uFB8A\u067E\u0686\u0698\u06AF]")
_HTML = re.compile(r"<[^>]+>")
_URL = re.compile(r"(https?://\S+|www\.\S+)")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002700-\U000027BF\U0001F000-\U0001F0FF\U00002190-\U000021FF\U00002B00-\U00002BFF\uFE0F\u200D]")
_PUNCT = re.compile(r"[^\w\s\u200c]")
_DIGIT = re.compile(r"[0-9۰-۹٠-٩]+")
_SPACE = re.compile(r"\s+")
_ELONGATION = re.compile(r"(.)\1{2,}")


def persian_ratio(text: str) -> float:
    if not isinstance(text, str) or not text:
        return 0.0
    return len(_PERSIAN.findall(text)) / len(text)


def clean_persian_text(text: str, remove_digits: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    for pattern in (_HTML, _URL, _EMAIL, _MENTION, _HASHTAG, _EMOJI):
        text = pattern.sub(" ", text)
    text = _NORMALIZER.normalize(_ELONGATION.sub(r"\1", text))
    if remove_digits:
        text = _DIGIT.sub(" ", text)
    text = _SPACE.sub(" ", _PUNCT.sub(" ", text)).strip()
    return " ".join(token for token in text.split() if token not in _STOPWORDS)
