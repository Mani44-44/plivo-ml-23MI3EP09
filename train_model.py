import argparse
import csv
import json
import os
import pickle
import sys
import numpy as np

# Changed from GradientBoostingClassifier to LogisticRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from starter_features import load_wav
from eot_features import extract_all_for_turn, FEATURE_NAMES

def load_dataset(data_dir):
    # [Keep your exact existing load_dataset code here]
    rows = list(csv.DictReader(open(os.path.join(data_dir, "labels.csv"))))
    by_turn = {}
    for r in rows:
        by_turn.setdefault(r["turn_id"], []).append(r)

    X, y, groups, keys = [], [], [], []
    cache = {}
    for turn_id, turn_rows in by_turn.items():
        turn_rows = sorted(turn_rows, key=lambda r: int(r["pause_index"]))
        path = os.path.join(data_dir, turn_rows[0]["audio_file"])
        if path not in cache:
            cache[path] = load_wav(path)
        x, sr = cache[path]
        pauses = [(int(r["pause_index"]), float(r["pause_start"])) for r in turn_rows]
        feats_list = extract_all_for_turn(x, sr, pauses)
        for r, feats in zip(turn_rows, feats_list):
            X.append(feats)
            y.append(1 if r["label"] == "eot" else 0)
            groups.append(turn_id)
            keys.append((turn_id, int(r["pause_index"])))
    return np.array(X, dtype=np.float32), np.array(y), np.array(groups), keys

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV

def make_model():
    # Brought back GBM, but heavily constrained to prevent overfitting on 500 samples
    base = GradientBoostingClassifier(
        n_estimators=120, 
        max_depth=3,               # Keep trees very shallow
        min_samples_leaf=10,       # Force generalization: at least 10 samples per leaf
        learning_rate=0.05, 
        subsample=0.8,             # Stochastic boosting helps prevent overfitting
        random_state=42
    )
    return CalibratedClassifierCV(base, method="sigmoid", cv=4)

def cross_validate(X, y, groups, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    aucs = []
    # This array will hold the prediction for EVERY pause, 
    # generated only when that pause was in the 'test' fold.
    oof_pred = np.zeros(len(y)) 
    
    for tr, te in gkf.split(X, y, groups):
        scaler = StandardScaler().fit(X[tr])
        Xtr, Xte = scaler.transform(X[tr]), scaler.transform(X[te])
        clf = make_model()
        clf.fit(Xtr, y[tr])
        
        # We save probabilities here
        p = clf.predict_proba(Xte)[:, 1]
        oof_pred[te] = p 
        
        if len(set(y[te])) > 1:
            from sklearn.metrics import roc_auc_score
            aucs.append(roc_auc_score(y[te], p))
            
    return np.mean(aucs), oof_pred

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dirs", nargs="+", required=True)
    ap.add_argument("--model_out", default="model.pkl")
    ap.add_argument("--report_out", default="cv_report.json")
    args = ap.parse_args()

    all_X, all_y, all_groups, all_keys, all_lang = [], [], [], [], []
    for d in args.data_dirs:
        lang = os.path.basename(os.path.normpath(d))
        X, y, groups, keys = load_dataset(d)
        all_X.append(X)
        all_y.append(y)
        all_groups.extend([f"{lang}::{g}" for g in groups])
        all_keys.extend([(lang, k[0], k[1]) for k in keys])
        all_lang.extend([lang] * len(y))
        print(f"{lang}: {len(y)} pauses from {len(set(groups))} turns ({y.mean()*100:.1f}% EOT)")

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    groups = np.array(all_groups)

    mean_auc, oof = cross_validate(X, y, groups)
    print(f"\nGroupKFold CV mean AUC (held-out turns): {mean_auc:.3f}")

    # === NEW: GENERATE OUT-OF-FOLD PREDICTIONS FOR TRUE SCORE.PY EVALUATION ===
    oof_rows = []
    for i in range(len(y)):
        lang, turn_id, p_idx = all_keys[i]
        oof_rows.append({
            "lang": lang,
            "turn_id": turn_id,
            "pause_index": p_idx,
            "p_eot": f"{oof[i]:.4f}"
        })
    
    with open("oof_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["lang", "turn_id", "pause_index", "p_eot"])
        w.writeheader()
        w.writerows(oof_rows)
    print("Saved true Out-Of-Fold predictions to oof_predictions.csv")

    # refit final model on ALL data
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    final_clf = make_model()
    final_clf.fit(Xs, y)

    with open(args.model_out, "wb") as f:
        pickle.dump({
            "model": final_clf,
            "scaler": scaler,
            "feature_names": FEATURE_NAMES,
        }, f)
    print(f"saved model -> {args.model_out}")

if __name__ == "__main__":
    main()