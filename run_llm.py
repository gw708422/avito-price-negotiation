# -*- coding: utf-8 -*-
"""Запуск LLM-предсказаний по CSV с кэшем и многопоточностью.

Использование:
    DEEPSEEK_API_KEY=... python3 run_llm.py val.csv val_llm_pred.csv [--workers 20]

Кэш сохраняется в llm_cache.json (chat_id -> предсказание), чтобы прерванный
прогон можно было продолжить без повторной оплаты запросов.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from solve import predict_dialog_llm, predict_dialog, predict_dialog_strict, predict_llm_raw

CACHE_FILE = "llm_cache.json"
_lock = threading.Lock()


def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict) -> None:
    with _lock:
        tmp = CACHE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
        os.replace(tmp, CACHE_FILE)


def process_row(row: dict, cache: dict, use_llm: bool) -> str:
    cid = row["chat_id"]
    if cid in cache and isinstance(cache[cid], dict):
        return cache[cid]["final"]
    v = row.get("vertical")
    rule = predict_dialog(row["payload"], v)
    strict = predict_dialog_strict(row["payload"], v)
    if use_llm:
        llm_raw = predict_llm_raw(row["payload"], v)
        final = predict_dialog_llm(row["payload"], v)
    else:
        llm_raw = "NONE"
        final = rule
    with _lock:
        cache[cid] = {"llm_raw": llm_raw, "rule": rule, "strict": strict, "final": final}
    return final


def main() -> None:
    global CACHE_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--no-llm", action="store_true", help="только правила, без LLM")
    ap.add_argument("--cache", default=CACHE_FILE)
    args = ap.parse_args()

    CACHE_FILE = args.cache

    rows = []
    with open(args.input, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    cache = load_cache()
    out_rows = [None] * len(rows)

    def work(i):
        return i, process_row(rows[i], cache, use_llm=not args.no_llm)

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, i): i for i in range(len(rows))}
        for fut in as_completed(futs):
            i, pred = fut.result()
            out_rows[i] = pred
            done += 1
            if done % 500 == 0:
                save_cache(cache)
                print(f"  ... {done}/{len(rows)}", file=sys.stderr, flush=True)

    save_cache(cache)

    with open(args.output, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chat_id", "target_price"])
        for r, pred in zip(rows, out_rows):
            w.writerow([r["chat_id"], pred])
    print(f"Записано {len(rows)} строк в {args.output}")


if __name__ == "__main__":
    main()
