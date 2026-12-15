# -*- coding: utf-8 -*-
"""Пайплайн: по диалогу предсказать максимальную цену покупателя (или NONE)."""
from __future__ import annotations

import json

from numbers import find_price_candidates, preprocess, normalize_price, Candidate
from filter import is_buyer_price, has_strong_lead
import llm


def _buyer_messages(payload: str) -> list[str]:
    msgs = json.loads(payload)
    return [m.get("text", "") for m in msgs if m.get("side") is False]


def predict_dialog(payload: str, vertical: str | None = None) -> str:
    """Детерминированное правило: текст максимальной цены покупателя или 'NONE'."""
    best: Candidate | None = None
    for raw in _buyer_messages(payload):
        text = preprocess(raw)
        for c in find_price_candidates(text):
            if not is_buyer_price(text, c.start, c.end, c.span):
                continue
            if best is None or c.value > best.value:
                best = c
    return best.span if best is not None else "NONE"


def predict_dialog_strict(payload: str, vertical: str | None = None) -> str:
    """Строгое правило: только цены с явной затравкой («за», «максимум»…)."""
    best: Candidate | None = None
    for raw in _buyer_messages(payload):
        text = preprocess(raw)
        for c in find_price_candidates(text):
            if not any(ch.isdigit() for ch in c.span):
                continue  # числительные словами слишком шумны — пропускаем
            if not is_buyer_price(text, c.start, c.end, c.span):
                continue
            if not has_strong_lead(text, c.start, c.end):
                continue
            if best is None or c.value > best.value:
                best = c
    return best.span if best is not None else "NONE"


def _candidate_spans(payload: str) -> list[str]:
    """Все уникальные кандидаты-цены из реплик покупателя (в порядке появления)."""
    seen: list[str] = []
    for raw in _buyer_messages(payload):
        text = preprocess(raw)
        for c in find_price_candidates(text):
            if c.span not in seen:
                seen.append(c.span)
    return seen


def _normalize_llm_answer(ans: str, raw_texts: list[str], cleaned_texts: list[str]) -> str | None:
    """Привести ответ LLM к точной подстроке реплики покупателя (или None)."""
    ans = ans.strip()
    for pref in ("за ", "до ", "максимум ", "макс ", "за", "до"):
        if ans.lower().startswith(pref) and len(ans) > len(pref):
            ans = ans[len(pref):].lstrip()
    ans = ans.rstrip("?.! \u00a0")
    if not ans:
        return None
    for t in cleaned_texts + raw_texts:
        if ans in t and normalize_price(ans) is not None:
            return ans
    return None


def predict_llm_raw(payload: str, vertical: str | None = None) -> str:
    """Сырой ответ LLM (распарсенное поле answer, без фолбэка). 'NONE' при сбое."""
    candidates = _candidate_spans(payload)
    try:
        raw = llm.chat([
            {"role": "system", "content": llm.SYSTEM_PROMPT},
            {"role": "user", "content": llm.build_user_prompt(payload, vertical or "", candidates)},
        ])
        return llm.parse_answer(raw)
    except Exception:
        return "NONE"


def predict_dialog_llm(payload: str, vertical: str | None = None) -> str:
    """LLM-предсказание с фолбэком на строгое правило."""
    raw_texts = _buyer_messages(payload)
    cleaned_texts = [preprocess(t) for t in raw_texts]

    ans = predict_llm_raw(payload, vertical)
    got = _normalize_llm_answer(ans, raw_texts, cleaned_texts)
    if got is not None:
        return got
    # LLM сказал NONE или вернул невалидный текст — строгое правило
    return predict_dialog_strict(payload, vertical)
