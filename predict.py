"""Predict p_eot for every pause in a data folder using the trained model.

    python predict.py --data_dir eot_data/hindi --out predictions.csv

Must work on a folder with the same structure/labels schema it has never
seen (unseen turns). Loads a model trained offline (train_model.py); does
NOT fit anything here. All features use only audio in [0, pause_start),
per the causality rule.
"""
import argparse
import csv
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from starter_features import load_wav
from eot_features import extract_all_for_turn

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        bundle = pickle.load(f)
    model, scaler = bundle["model"], bundle["scaler"]

    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "labels.csv"))))
    by_turn = {}
    for r in rows:
        by_turn.setdefault(r["turn_id"], []).append(r)

    cache = {}
    out_rows = []
    for turn_id, turn_rows in by_turn.items():
        turn_rows = sorted(turn_rows, key=lambda r: int(r["pause_index"]))
        path = os.path.join(args.data_dir, turn_rows[0]["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        pauses = [(int(r["pause_index"]), float(r["pause_start"])) for r in turn_rows]
        feats_list = extract_all_for_turn(x, sr, pauses)
        Xs = scaler.transform(np.array(feats_list, dtype=np.float32))
        probs = model.predict_proba(Xs)[:, 1]
        for r, p in zip(turn_rows, probs):
            out_rows.append({
                "turn_id": r["turn_id"],
                "pause_index": r["pause_index"],
                "p_eot": f"{p:.4f}",
            })

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["turn_id", "pause_index", "p_eot"])
        w.writeheader()
        w.writerows(out_rows)
    print(f"wrote {len(out_rows)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
