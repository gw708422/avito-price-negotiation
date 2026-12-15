# -*- coding: utf-8 -*-
"""Оценка качества: F1 по каждой вертикали и макро-F1 (точное совпадение текста)."""
from __future__ import annotations

import csv
import json
from collections import defaultdict

from solve import predict_dialog


def evaluate(path: str, limit: int | None = None) -> dict:
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if limit:
        rows = rows[:limit]

    stats = defaultdict(lambda: {"T": 0, "P": 0, "C": 0})
    for r in rows:
        v = r["vertical"]
        gold = r["target"]
        pred = predict_dialog(r["payload"], v)
        t_is_price = gold != "NONE"
        p_is_price = pred != "NONE"
        if t_is_price:
            stats[v]["T"] += 1
        if p_is_price:
            stats[v]["P"] += 1
        if t_is_price and p_is_price and pred == gold:
            stats[v]["C"] += 1

    f1s = {}
    for v in ["Goods", "Transport", "Realty", "Services"]:
        T = stats[v]["T"]
        P = stats[v]["P"]
        C = stats[v]["C"]
        f1 = (2 * C / (P + T)) if (P + T) > 0 else 0.0
        f1s[v] = f1
    macro = sum(f1s.values()) / 4
    return {"per_vertical": f1s, "macro": macro, "stats": dict(stats)}


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "val.csv"
    res = evaluate(path)
    print("F1 по вертикалям:")
    for v, f in res["per_vertical"].items():
        s = res["stats"][v]
        print(f"  {v:10s} F1={f:.4f}  (T={s['T']}, P={s['P']}, C={s['C']})")
    print(f"\nМакро-F1 = {res['macro']:.4f}")
