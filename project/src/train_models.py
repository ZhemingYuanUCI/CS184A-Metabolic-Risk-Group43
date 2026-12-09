"""Train the final models on the training split and save them for the demo notebook.

Usage: python train_models.py <train.csv> <models_dir>
Saves no_blood_lr, no_blood_rf, all_features_rf, survey_only_lr, waist_only_lr (.joblib)
and thresholds.json (global and age-specific thresholds from out-of-fold training predictions).
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis import BODY, LABS, SEED, load, lr, pipe, rf  # noqa: E402


def threshold_for(oof, y, target=0.85):
    """Highest probability cut-off whose sensitivity on (oof, y) is at least `target`."""
    ts = np.sort(np.unique(oof))[::-1]
    return float(max(t for t in ts if ((oof >= t) & (y == 1)).sum() / (y == 1).sum() >= target))


def feature_sets(columns):
    feats = [c for c in columns if c not in ('id', 'target')]
    return {'A': feats, 'B': [c for c in feats if c not in LABS], 'C': [c for c in feats if c not in LABS + BODY]}


def split(path):
    raw, df = load(path)
    kept = df[raw.hba1c.notna()].copy()
    sets = feature_sets(raw.columns)
    Xtr, Xte, ytr, yte = train_test_split(kept[sets['A']], kept.target, test_size=0.2,
                                          stratify=kept.target, random_state=SEED)
    return kept, sets, Xtr, Xte, ytr, yte


def main(path, out):
    os.makedirs(out, exist_ok=True)
    _, sets, Xtr, Xte, ytr, yte = split(path)
    models = {
        'no_blood_lr': (sets['B'], lr()),
        'no_blood_rf': (sets['B'], rf()),
        'all_features_rf': (sets['A'], rf()),
        'survey_only_lr': (sets['C'], lr()),
        'waist_only_lr': (['waist_cm'], lr()),
    }
    for name, (f, m) in models.items():
        joblib.dump({'features': f, 'model': pipe(f, m).fit(Xtr[f], ytr)}, os.path.join(out, f'{name}.joblib'), compress=3)
    B = sets['B']
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(pipe(B, lr()), Xtr[B], ytr, cv=cv, method='predict_proba')[:, 1]
    ag = pd.cut(Xtr.age, [17, 39, 59, 80], labels=['18-39', '40-59', '60+']).astype(str).values
    y = ytr.values
    thr = {'global': threshold_for(oof, y),
           'by_age': {g: threshold_for(oof[ag == g], y[ag == g]) for g in ['18-39', '40-59', '60+']}}
    with open(os.path.join(out, 'thresholds.json'), 'w') as fh:
        json.dump(thr, fh, indent=1)
    print('saved models and thresholds:', thr)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
