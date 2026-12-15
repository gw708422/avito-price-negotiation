# -*- coding: utf-8 -*-
"""Извлечение ценовых кандидатов из текста и их нормализация к числу.

Задача: по тексту реплики покупателя найти все фрагменты, похожие на цену
(«спаны»), и вернуть для каждого (span_text, value).  Точный текст спана нужен
для финального ответа (метрика — посимвольное совпадение), числовое значение —
для выбора максимума среди нескольких предложений покупателя.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Candidate:
    span: str        # точный текст фрагмента, как в сообщении
    start: int       # позиция начала в тексте
    end: int         # позиция конца
    value: float     # нормализованное числовое значение


# ---------------------------------------------------------------------------
# Числительные словами.
# ---------------------------------------------------------------------------
_UNITS = {
    "ноль": 0, "нуль": 0, "один": 1, "одна": 1, "одну": 1, "одного": 1,
    "два": 2, "две": 2, "двух": 2, "двушку": 2, "двушка": 2,
    "три": 3, "трёх": 3, "трех": 3, "трёшку": 3, "трешку": 3, "трёхсот": 300,
    "четыре": 4, "четырёх": 4, "четырех": 4,
    "пять": 5, "пяти": 5, "пятёрку": 5, "пятерку": 5,
    "шесть": 6, "шести": 6, "шестёрку": 6, "шестерку": 6,
    "семь": 7, "семи": 7, "семёрку": 7, "семерку": 7,
    "восемь": 8, "восьми": 8,
    "девять": 9, "девяти": 9,
    "десять": 10, "десятку": 10,
    "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14,
    "пятнадцать": 15, "шестнадцать": 16, "семнадцать": 17,
    "восемнадцать": 18, "девятнадцать": 19,
}
_TENS = {
    "двадцать": 20, "двадцатку": 20, "двадцатка": 20,
    "тридцать": 30, "сорок": 40,
    "пятьдесят": 50, "полтинник": 50, "полтос": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
}
_HUNDREDS = {
    "сто": 100, "сотню": 100, "сотня": 100, "сотку": 100, "сотен": 100, "сотни": 100,
    "двести": 200, "триста": 300, "четыреста": 400, "пятьсот": 500,
    "шестьсот": 600, "семьсот": 700, "восемьсот": 800, "девятьсот": 900,
}
_THOUSAND_WORDS = {"тысяча", "тысячу", "тысячи", "тысяч", "тысячей", "тыс", "тыща", "тыщи"}
_MILLION_WORDS = {
    "миллион", "миллиона", "миллионов", "миллионе", "мильон", "мильона",
    "лям", "ляма", "лимон", "лимона", "лямон", "лямона", "мил", "мила",
}
_CURRENCY_WORDS = {
    "рубль", "рубля", "рублей", "руб", "р", "рэ", "дирхам", "дирхамов",
    "доллар", "долларов", "евро", "уе", "ус", "нал", "наличными", "наличные",
    "тыс",  # не используется: уточняется ниже
}
# всё-таки «тыс» — величина, а не валюта; убираем из валюты
_CURRENCY_WORDS -= {"тыс"}

_SLANG_EXTRA = {
    "штука": 1000, "штуку": 1000, "косарь": 1000, "косаря": 1000,
    "полтора": 1.5, "полторы": 1.5, "единичку": 1, "единичка": 1,
}

# Полный словарь одиночных числительных (для «сотку», «тысячу» и т.п.)
_NUM_WORDS = {}
for _d in (_UNITS, _TENS, _HUNDREDS):
    _NUM_WORDS.update(_d)
_NUM_WORDS.update(_SLANG_EXTRA)
_NUM_WORDS.update({w: 1000 for w in _THOUSAND_WORDS if w in {"тысяча", "тысячу", "тысячи", "тысяч", "тысячей"}})
_NUM_WORDS.update({w: 1_000_000 for w in _MILLION_WORDS})

# ---------------------------------------------------------------------------
# Суффиксы (после цифрового ядра): «тыс», «тр», «млн», «руб», «т.р.» и т.п.
# ---------------------------------------------------------------------------
_SUFFIX_TOKEN_RE = re.compile(
    r"""
    (?:
        тысяч\w* | тыс\w* | тыщ\w* | тр | т | к
      | штук\w* | косар\w*
      | миллион\w* | мильон\w* | млн | мл | лям\w* | лимон\w* | лямон\w* | мил\w* | м
      | руб\w* | рэ | дирхам\w* | доллар\w* | евро | у\.е\.? | usd | eur
      | ₽ | \$ | € | £ | р
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

_SINGLE_LETTERS = {"т", "м", "к", "р"}


def _token_is_thousand(tok: str) -> bool:
    return tok.startswith(("тысяч", "тыс", "тыщ", "штук", "косар")) or tok in ("тр", "т", "к")


def _token_is_million(tok: str) -> bool:
    return tok.startswith(("миллион", "мильон", "лям", "лимон", "лямон", "мил")) or tok in ("млн", "мл", "м")


def _token_is_currency(tok: str) -> bool:
    return tok.startswith(("руб", "рэ", "дирхам", "доллар", "евро", "у.")) or tok in ("р", "₽", "$", "€", "£", "usd", "eur")


# ---------------------------------------------------------------------------
# Цифровое ядро.
# ---------------------------------------------------------------------------
_CORE_RE = re.compile(
    r"""
    (?<![A-Za-z0-9])
    (
        \d+(?:[ \u00a0]\d{3})+         # 3700 000 | 1 000 000
      | \d{1,3}(?:\.\d{3})+            # 200.000 | 1.500.000
      | \d+(?:[.,]\d+)?                # 500 | 12,5 | 2.75
    )
    """,
    re.VERBOSE,
)

# Магнитуда ПЕРЕД цифрой: «миллион 700», «мил 5».
_MAG_BEFORE_RE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9])"
    r"(миллион\w*|мильон\w*|лям\w*|лимон\w*|мил\w*|тысяч\w*)"
    r"\s*(\d+(?:[.,]\d+)?)",
    re.IGNORECASE,
)


def _digit_to_value(num_text: str) -> float:
    """Цифровую строку (с . , и пробелами) превратить в число."""
    s = num_text.replace("\u00a0", " ").strip()
    if " " in s:
        return float(s.replace(" ", ""))
    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    elif "." in s:
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
            s = s.replace(".", "")
    return float(s)


def _parse_suffix_multiplier(suffix: str) -> float | None:
    """Разобрать суффикс («тыс рублей», «т.р.», «млн руб») в множитель.

    Возвращает множитель (>=1) или None, если встретился неизвестный токен.
    """
    pos = 0
    mult = 1.0
    n = len(suffix)
    while pos < n:
        m = re.match(r"[ \u00a0.,]+", suffix[pos:])
        if m:
            pos += m.end()
        if pos >= n:
            break
        m = _SUFFIX_TOKEN_RE.match(suffix, pos)
        if not m:
            return None
        tok = m.group(0).rstrip(".").lower()
        # одиночные буквы не должны «залезать» внутрь слова («кг», «мкм»)
        if tok in _SINGLE_LETTERS:
            nxt = suffix[m.end():m.end() + 1]
            if nxt and nxt.isalpha():
                return None
        if _token_is_thousand(tok):
            mult *= 1000
        elif _token_is_million(tok):
            mult *= 1_000_000
        elif _token_is_currency(tok):
            pass
        else:
            return None
        pos = m.end()
    return mult


def _parse_hundreds(tokens: list[str]) -> float | None:
    v = 0.0
    for tok in tokens:
        if tok in _HUNDREDS:
            v += _HUNDREDS[tok]
        elif tok in _TENS:
            v += _TENS[tok]
        elif tok in _UNITS:
            v += _UNITS[tok]
        elif tok in _SLANG_EXTRA:
            v += _SLANG_EXTRA[tok]
        else:
            return None
    return v


def parse_ru_numeral(words: list[str]) -> float | None:
    """Разобрать последовательность русских числительных в число.

    Поддерживает «пятьсот тысяч», «сорок восемь», «миллион пятьдесят».
    Слова-валюты уже должны быть удалены из списка.
    """
    total = 0.0
    cur: list[str] = []
    last_mag = None
    for tok in words:
        if tok in _THOUSAND_WORDS:
            g = _parse_hundreds(cur) if cur else 1.0
            if g is None:
                return None
            total += g * 1000
            cur = []
            last_mag = "k"
        elif tok in _MILLION_WORDS:
            g = _parse_hundreds(cur) if cur else 1.0
            if g is None:
                return None
            total += g * 1_000_000
            cur = []
            last_mag = "m"
        else:
            cur.append(tok)
    if cur:
        g = _parse_hundreds(cur)
        if g is None:
            return None
        if last_mag == "m":
            # «миллион пятьдесят» = 1 050 000
            total += g * 1000
        else:
            total += g
    return total


# Токен для слов-чисел/магнитуд/валют (для поиска фраз словами).
_WORD_NUM_TOKEN = (
    "|".join(
        re.escape(w)
        for w in sorted(
            set(_UNITS) | set(_TENS) | set(_HUNDREDS) | _THOUSAND_WORDS | _MILLION_WORDS | _CURRENCY_WORDS | set(_SLANG_EXTRA),
            key=len,
            reverse=True,
        )
    )
)
_WORD_PHRASE_RE = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9])(" + _WORD_NUM_TOKEN + r")(?:\s+(" + _WORD_NUM_TOKEN + r"))*(?![A-Za-zА-Яа-яЁё])",
    re.IGNORECASE,
)


def normalize_price(span: str) -> float | None:
    """Нормализовать текстовый спан цены в число.  None — если это не цена."""
    if span is None or not span.strip():
        return None
    t = span.strip()

    low = t.lower().strip()
    if low in _NUM_WORDS:
        return float(_NUM_WORDS[low])

    # Слово-магнитуда перед цифрой: «миллион 700», «мил 5»
    m = re.fullmatch(r"(миллион\w*|мильон\w*|лям\w*|лимон\w*|мил\w*|тысяч\w*)\s*(\d+(?:[.,]\d+)?)", t, re.IGNORECASE)
    if m:
        mag = m.group(1).lower()
        base = _digit_to_value(m.group(2))
        if mag.startswith(("миллион", "мильон")):
            # «миллион 700» = 1 700 000
            return 1_000_000 + base * 1000
        if mag.startswith(("лям", "лимон", "мил")):
            # сленг: «мил 5» = 5 млн
            return base * 1_000_000
        if mag.startswith("тысяч"):
            return base * 1000
        return base

    # Полностью словами: «сотку», «пятьсот тысяч», «сорок восемь», «тысячу рублей»
    if re.fullmatch(r"[A-Za-zА-Яа-яЁё\s]+", t):
        toks = low.split()
        toks = [w for w in toks if w not in _CURRENCY_WORDS]
        if toks:
            v = parse_ru_numeral(toks)
            if v is not None:
                return float(v)
        return None

    # Цифровое ядро + суффикс
    core = re.match(r"\d+(?:[ \u00a0]\d{3})+|\d{1,3}(?:\.\d{3})+|\d+(?:[.,]\d+)?", t)
    if not core:
        return None
    num_text = core.group(0)
    suffix = t[core.end():].strip().rstrip(".,!?")
    value = _digit_to_value(num_text)
    if suffix:
        mult = _parse_suffix_multiplier(suffix)
        if mult is None:
            return None
        value *= mult
    return value


def _extend_suffix(text: str, pos: int) -> tuple[str, int]:
    """От pos захватить известные суффиксы (1-3 токена с точками/пробелами)."""
    end = pos
    seen = 0
    while seen < 3:
        sep = re.match(r"[ \u00a0.,]*", text[end:])
        off = sep.end() if sep else 0
        m = _SUFFIX_TOKEN_RE.match(text, end + off)
        if not m:
            break
        tok = m.group(0).rstrip(".").lower()
        tok_len = m.end() - m.start()
        # одиночная буква не должна захватывать продолжение слова («кг», «мкм»)
        if tok in _SINGLE_LETTERS:
            nxt = text[end + off + tok_len:end + off + tok_len + 1]
            if nxt and nxt.isalpha():
                break
        end = end + off + tok_len
        seen += 1
    return text[pos:end], end


def preprocess(text: str) -> str:
    """Нормализовать текст перед поиском: убрать литеральные \\uXXXX и плейсхолдеры <...>."""
    text = re.sub(r"\\u[0-9A-Fa-f]{4}", " ", text)
    text = re.sub(r"<[^<>]*>", " ", text)
    return text


def find_price_candidates(text: str) -> list[Candidate]:
    """Найти все ценоподобные фрагменты в тексте, вернуть с нормализованным значением."""
    if not text:
        return []
    text = preprocess(text)
    out: list[Candidate] = []

    # 1) цифровые ядра + суффиксы
    for m in _CORE_RE.finditer(text):
        start = m.start()
        suffix, end = _extend_suffix(text, m.end())
        span = m.group(1) + suffix
        val = normalize_price(span)
        if val is not None:
            out.append(Candidate(span=span, start=start, end=end, value=val))

    # 2) слово-магнитуда перед цифрой: «миллион 700», «мил 5»
    for m in _MAG_BEFORE_RE.finditer(text):
        span = m.group(0)
        val = normalize_price(span)
        if val is not None:
            out.append(Candidate(span=span, start=m.start(), end=m.end(), value=val))

    # 3) фразы словами: «пятьсот тысяч», «сотку», «за шесть»
    for m in _WORD_PHRASE_RE.finditer(text):
        span = m.group(0)
        val = normalize_price(span)
        if val is not None:
            out.append(Candidate(span=span, start=m.start(), end=m.end(), value=val))

    # Убрать дубли/вложенные спаны (оставить самый длинный при одинаковом старте)
    out.sort(key=lambda c: (c.start, -(c.end - c.start)))
    merged: list[Candidate] = []
    last_end = -1
    for c in out:
        if c.start >= last_end:
            merged.append(c)
            last_end = c.end
    return merged
