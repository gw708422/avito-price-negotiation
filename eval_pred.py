# -*- coding: utf-8 -*-
"""Оценка файла предсказаний против эталона (F1 по вертикалям, точное совпадение)."""
from __future__ import annotations

import csv
from collections import defaultdict


def evaluate_preds(gold_path: str, pred_path: str) -> None:
    gold = {}
    with open(gold_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gold[r["chat_id"]] = (r["vertical"], r["target"])

    preds = {}
    with open(pred_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            preds[r["chat_id"]] = r["target_price"]

    stats = defaultdict(lambda: {"T": 0, "P": 0, "C": 0})
    for cid, (v, tgt) in gold.items():
        pred = preds.get(cid, "NONE")
        t = tgt != "NONE"
        p = pred != "NONE"
        if t:
            stats[v]["T"] += 1
        if p:
            stats[v]["P"] += 1
        if t and p and pred == tgt:
            stats[v]["C"] += 1

    f1s = {}
    for v in ["Goods", "Transport", "Realty", "Services"]:
        s = stats[v]
        f1 = (2 * s["C"] / (s["P"] + s["T"])) if (s["P"] + s["T"]) > 0 else 0.0
        f1s[v] = f1
        print(f"  {v:10s} F1={f1:.4f}  (T={s['T']}, P={s['P']}, C={s['C']})")
    macro = sum(f1s.values()) / 4
    print(f"\nМакро-F1 = {macro:.4f}")


if __name__ == "__main__":
    import sys
    evaluate_preds(sys.argv[1], sys.argv[2])
