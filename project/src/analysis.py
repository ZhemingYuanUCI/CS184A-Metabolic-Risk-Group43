"""Metabolic-risk screening without blood tests: full analysis pipeline.

Usage: python analysis.py <train.csv> <out_dir>
Writes results.json and predictions.csv to out_dir.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
CAT = ['gender', 'ethnicity', 'education', 'marital_status',
       'vigorous_work_activity', 'moderate_work_activity', 'vigorous_recreational']
LABS = ['hba1c', 'hdl_mgdl', 'total_chol', 'triglycerides', 'ldl_mgdl', 'crp_mgl']
BODY = ['bmi', 'weight_kg', 'height_cm', 'waist_cm']
DIET = ['calories', 'carbs_g', 'fat_g', 'protein_g', 'sodium_mg', 'saturated_fat_g', 'protein_ratio']
ACT = ['vigorous_work_activity', 'moderate_work_activity', 'vigorous_minutes_per_day',
       'vigorous_recreational', 'moderate_rec_minutes', 'activity_score']
ETH = {1: 'Mexican American', 2: 'Other Hispanic', 3: 'NH White', 4: 'NH Black', 6: 'NH Asian', 7: 'Other/multi'}


def load(path):
    raw = pd.read_csv(path)
    df = raw.copy()
    for c, codes in [('education', [7, 9]), ('marital_status', [77, 99]),
                     ('vigorous_work_activity', [7, 9]), ('moderate_work_activity', [7, 9])]:
        df.loc[df[c].isin(codes), c] = np.nan
    for c in ['vigorous_minutes_per_day', 'moderate_rec_minutes']:
        df.loc[df[c] >= 7777, c] = np.nan
    return raw, df


def pipe(features, model):
    num = [c for c in features if c not in CAT]
    cat = [c for c in features if c in CAT]
    pre = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), num),
        ('cat', make_pipeline(SimpleImputer(strategy='most_frequent'), OneHotEncoder(handle_unknown='ignore')), cat)])
    return make_pipeline(pre, model)


def lr():
    return LogisticRegression(C=1.0, max_iter=5000)


def rf():
    return RandomForestClassifier(n_estimators=70, max_depth=10, min_samples_leaf=4, random_state=SEED, n_jobs=-1)


def boot_ci(y, p, fn, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(fn(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def sens(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return float(pred[y == 1].mean())


def spec(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return float(1 - pred[y == 0].mean())


def main(path, out):
    R = {}
    raw, df = load(path)
    feats_all = [c for c in raw.columns if c not in ('id', 'target')]

    # ---------- data audit ----------
    noA = raw.hba1c.isna()
    dup_all = raw.duplicated(subset=feats_all + ['target'], keep=False)
    kept = df[~noA].copy()
    R['audit'] = {
        'n_train_raw': int(len(raw)), 'n_features': len(feats_all),
        'no_hba1c': int(noA.sum()), 'no_hba1c_neg': int((raw[noA].target == 0).sum()),
        'no_hba1c_missing_hdl_tg_pct': float((raw[noA].hdl_mgdl.isna() & raw[noA].triglycerides.isna()).mean()),
        'dup_rows': int(dup_all.sum()), 'dup_rows_in_noA': int((dup_all & noA).sum()),
        'n_kept': int(len(kept)), 'pos_kept': int(kept.target.sum()), 'prev_kept': float(kept.target.mean()),
        'men': int((kept.gender == 1).sum()), 'women': int((kept.gender == 2).sum()),
        'age_min': int(kept.age.min()), 'age_max': int(kept.age.max()),
        'eth_counts': {ETH[int(k)]: int(v) for k, v in kept.ethnicity.value_counts().sort_index().items()},
        'hba1c_ge57': int((kept.hba1c >= 5.7).sum()),
        'hba1c_ge57_pos': int(kept[kept.hba1c >= 5.7].target.sum()),
        'missing_pct': {c: float(kept[c].isna().mean()) for c in
                        ['triglycerides', 'ldl_mgdl', 'hdl_mgdl', 'waist_cm', 'bmi', 'calories',
                         'poverty_ratio', 'vigorous_minutes_per_day', 'moderate_rec_minutes']},
    }
    # label reproducibility among HbA1c < 5.7 (visible criteria only; BP absent)
    low = kept[kept.hba1c < 5.7]
    m = low.gender == 1
    w = np.where(m, low.waist_cm > 102, low.waist_cm > 88)
    h = np.where(m, low.hdl_mgdl < 40, low.hdl_mgdl < 50)
    t = (low.triglycerides >= 150).values
    ncrit = w.astype(int) + h.astype(int) + t.astype(int)
    R['audit']['low_hba1c'] = {
        'n': int(len(low)), 'pos': int(low.target.sum()),
        'pos_with_0_visible': int(((ncrit == 0) & (low.target == 1)).sum()),
        'neg_with_3_visible': int(((ncrit == 3) & (low.target == 0)).sum()),
        'pos_rate_by_ncrit': {int(k): [int(v.sum()), int(len(v))] for k, v in low.target.groupby(ncrit)},
    }
    # prevalence by age group
    ag = pd.cut(kept.age, [17, 39, 59, 80], labels=['18-39', '40-59', '60+'])
    R['audit']['prev_by_age'] = {str(k): float(v) for k, v in kept.target.groupby(ag, observed=True).mean().items()}

    # ---------- split ----------
    y = kept.target
    X = kept[feats_all]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    R['split'] = {'train': int(len(Xtr)), 'test': int(len(Xte)), 'test_pos': int(yte.sum()), 'test_neg': int((yte == 0).sum())}

    sets = {'A': feats_all,
            'B': [c for c in feats_all if c not in LABS],
            'C': [c for c in feats_all if c not in LABS + BODY]}
    R['set_sizes'] = {k: len(v) for k, v in sets.items()}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # ---------- main comparison ----------
    preds = pd.DataFrame({'y': yte.values, 'age': Xte.age.values, 'gender': Xte.gender.values,
                          'ethnicity': Xte.ethnicity.values, 'poverty_ratio': Xte.poverty_ratio.values})
    R['models'] = {}
    fitted = {}
    specs = [(s, mn) for s in 'ABC' for mn in ('LR', 'RF')] + [('W', 'LR')]
    for s, mn in specs:
        f = ['waist_cm'] if s == 'W' else sets[s]
        model = pipe(f, lr() if mn == 'LR' else rf())
        cvs = cross_val_score(model, Xtr[f], ytr, cv=cv, scoring='roc_auc')
        model.fit(Xtr[f], ytr)
        p = model.predict_proba(Xte[f])[:, 1]
        key = 'waist_only' if s == 'W' else f'{s}_{mn}'
        fitted[key] = model
        preds[key] = p
        R['models'][key] = {
            'auroc': float(roc_auc_score(yte, p)), 'auroc_ci': boot_ci(yte, p, roc_auc_score),
            'cv_mean': float(cvs.mean()), 'cv_sd': float(cvs.std()),
            'prauc': float(average_precision_score(yte, p)), 'brier': float(brier_score_loss(yte, p)),
        }
        fpr, tpr, _ = roc_curve(yte, p)
        R['models'][key]['roc'] = [fpr.round(4).tolist(), tpr.round(4).tolist()]
    # paired bootstrap: B_LR minus waist_only
    rng = np.random.default_rng(SEED)
    diffs = []
    yv = yte.values
    for _ in range(1000):
        i = rng.integers(0, len(yv), len(yv))
        diffs.append(roc_auc_score(yv[i], preds['B_LR'].values[i]) - roc_auc_score(yv[i], preds['waist_only'].values[i]))
    R['diff_B_LR_vs_waist'] = [float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]
    diffs = []
    for _ in range(1000):
        i = rng.integers(0, len(yv), len(yv))
        diffs.append(roc_auc_score(yv[i], preds['B_LR'].values[i]) - roc_auc_score(yv[i], preds['B_RF'].values[i]))
    R['diff_B_LR_vs_RF'] = [float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]

    # ---------- threshold from out-of-fold training predictions ----------
    B = sets['B']
    oof = cross_val_predict(pipe(B, lr()), Xtr[B], ytr, cv=cv, method='predict_proba')[:, 1]
    ts = np.sort(np.unique(oof))[::-1]
    R['threshold'] = {}
    pB = preds['B_LR'].values
    for target in [0.80, 0.85, 0.90, 0.95]:
        thr = max(t for t in ts if ((oof >= t) & (ytr.values == 1)).sum() / ytr.sum() >= target)
        pred = pB >= thr
        R['threshold'][f'{target:.2f}'] = {
            'thr': float(thr), 'sens': sens(yv, pred), 'spec': spec(yv, pred),
            'tp': int((pred & (yv == 1)).sum()), 'fn': int((~pred & (yv == 1)).sum()),
            'tn': int((~pred & (yv == 0)).sum()), 'fp': int((pred & (yv == 0)).sum())}
    thr85 = R['threshold']['0.85']['thr']
    preds['flag'] = (pB >= thr85).astype(int)
    R['threshold_85_ci'] = {
        'sens': boot_ci(yv, preds['flag'].values, sens), 'spec': boot_ci(yv, preds['flag'].values, spec)}

    # ---------- subgroups ----------
    preds['age_group'] = pd.cut(preds.age, [17, 39, 59, 80], labels=['18-39', '40-59', '60+']).astype(str)
    preds['sex'] = preds.gender.map({1: 'Male', 2: 'Female'})
    preds['eth'] = preds.ethnicity.map(ETH)
    preds['income'] = pd.cut(preds.poverty_ratio, [-1, 1.3, 3.5, 10], labels=['<1.3', '1.3-3.5', '>3.5']).astype(str)
    preds.loc[preds.poverty_ratio.isna(), 'income'] = 'missing'
    R['subgroups'] = {}
    for col in ['sex', 'age_group', 'income', 'eth']:
        for g, d in preds.groupby(col):
            yy, ff, pp = d.y.values, d.flag.values, d.B_LR.values
            R['subgroups'][f'{col}:{g}'] = {
                'n': int(len(d)), 'pos': int(yy.sum()), 'prev': float(yy.mean()),
                'sens': sens(yy, ff), 'sens_ci': boot_ci(yy, ff, sens),
                'spec': spec(yy, ff), 'spec_ci': boot_ci(yy, ff, spec),
                'auroc': float(roc_auc_score(yy, pp)) if 0 < yy.mean() < 1 else None}

    # ---------- feature importance (B, LR) ----------
    mB = fitted['B_LR']
    pi = permutation_importance(mB, Xte[B], yte, scoring='roc_auc', n_repeats=10, random_state=SEED)
    R['perm_single'] = {k: float(v) for k, v in sorted(zip(B, pi.importances_mean), key=lambda x: -x[1])}
    base = roc_auc_score(yte, mB.predict_proba(Xte[B])[:, 1])
    groups = {'Age': ['age'], 'BMI': ['bmi'], 'Waist': ['waist_cm'], 'Weight': ['weight_kg'], 'Height': ['height_cm'],
              'Sex': ['gender'], 'Ethnicity': ['ethnicity'], 'Income (poverty ratio)': ['poverty_ratio'],
              'Education': ['education'], 'Marital status': ['marital_status'],
              'Physical activity (6)': ACT, 'Diet (7)': DIET}
    rng = np.random.default_rng(SEED)
    R['perm_grouped'] = {}
    for g, cols in groups.items():
        drops = []
        for _ in range(30):
            Xp = Xte[B].copy()
            idx = rng.permutation(len(Xp))
            Xp[cols] = Xp[cols].values[idx]
            drops.append(base - roc_auc_score(yte, mB.predict_proba(Xp)[:, 1]))
        R['perm_grouped'][g] = [float(np.mean(drops)), float(np.std(drops))]
    coef = pd.Series(mB[-1].coef_[0], index=mB[0].get_feature_names_out())
    R['diet_coef'] = {k.replace('num__', ''): float(v) for k, v in coef.items() if k.replace('num__', '') in DIET}
    R['diet_corr_calories'] = {c: float(kept[['calories', c]].corr().iloc[0, 1]) for c in ['carbs_g', 'fat_g', 'protein_g']}
    calm = Xte.calories.notna()
    R['calories_alone_auc'] = float(roc_auc_score(yte[calm], Xte.calories[calm]))
    noD = [c for c in B if c not in DIET]
    mD = pipe(noD, lr()).fit(Xtr[noD], ytr)
    R['B_LR_no_diet_auroc'] = float(roc_auc_score(yte, mD.predict_proba(Xte[noD])[:, 1]))

    preds.to_csv(f'{out}/predictions.csv', index=False)
    with open(f'{out}/results.json', 'w') as fh:
        json.dump(R, fh, indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
