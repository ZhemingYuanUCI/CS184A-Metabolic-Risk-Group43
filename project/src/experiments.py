"""Additional experiments for the final report (builds on analysis.py).

Usage: python experiments.py <train.csv> <out_dir>
Writes extra.json to out_dir.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from analysis import BODY, CAT, DIET, LABS, SEED, boot_ci, load, lr, pipe, rf  # noqa: E402

warnings.filterwarnings('ignore')


def pipe_custom(features, model, add_indicator=False, dense=False):
    num = [c for c in features if c not in CAT]
    cat = [c for c in features if c in CAT]
    pre = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median', add_indicator=add_indicator), StandardScaler()), num),
        ('cat', make_pipeline(SimpleImputer(strategy='most_frequent'),
                              OneHotEncoder(handle_unknown='ignore', sparse_output=not dense)), cat)])
    return make_pipeline(pre, model)


def thr_for(oof, y, target=0.85):
    ts = np.sort(np.unique(oof))[::-1]
    return max(t for t in ts if ((oof >= t) & (y == 1)).sum() / (y == 1).sum() >= target)


def main(path, out):
    E = {}
    raw, df = load(path)
    feats = [c for c in raw.columns if c not in ('id', 'target')]
    kept = df[raw.hba1c.notna()].copy()
    y = kept.target
    X = kept[feats]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    sets = {'A': feats, 'B': [c for c in feats if c not in LABS], 'C': [c for c in feats if c not in LABS + BODY]}
    B = sets['B']
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    def evaluate(model, f, Xa=Xtr, Xb=Xte):
        model.fit(Xa[f], ytr)
        p = model.predict_proba(Xb[f])[:, 1]
        return float(roc_auc_score(yte, p)), boot_ci(yte, p, roc_auc_score), p

    # ---- (1) hyperparameter tuning with 5-fold CV on training data ----
    E['tuning'] = {}
    for s in 'ABC':
        f = sets[s]
        g = GridSearchCV(pipe(f, LogisticRegression(max_iter=5000)),
                         {'logisticregression__C': [0.001, 0.01, 0.1, 1, 10, 100]}, cv=cv, scoring='roc_auc')
        g.fit(Xtr[f], ytr)
        a, ci, _ = evaluate(g.best_estimator_, f)
        E['tuning'][f'{s}_LR'] = {'best': {k.split('__')[1]: v for k, v in g.best_params_.items()},
                                  'cv': float(g.best_score_), 'test': a, 'ci': ci}
        g = GridSearchCV(pipe(f, RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)),
                         {'randomforestclassifier__max_depth': [4, 6, 10, None],
                          'randomforestclassifier__min_samples_leaf': [1, 4, 10, 20]}, cv=cv, scoring='roc_auc')
        g.fit(Xtr[f], ytr)
        a, ci, _ = evaluate(g.best_estimator_, f)
        E['tuning'][f'{s}_RF'] = {'best': {k.split('__')[1]: (v if v is not None else 'None') for k, v in g.best_params_.items()},
                                  'cv': float(g.best_score_), 'test': a, 'ci': ci}
        print('tuned', s, E['tuning'][f'{s}_LR'], E['tuning'][f'{s}_RF'], flush=True)

    # ---- (2) other classifiers from class on set B ----
    E['other_models'] = {}
    cands = {
        'Gaussian naive Bayes': (pipe_custom(B, GaussianNB(), dense=True), {}),
        'k-nearest neighbors': (pipe(B, KNeighborsClassifier()), {'kneighborsclassifier__n_neighbors': [5, 15, 31, 51, 101, 201]}),
        'Neural network (MLP)': (pipe(B, MLPClassifier(hidden_layer_sizes=(32, 16), early_stopping=True, max_iter=500, random_state=SEED)),
                                 {'mlpclassifier__alpha': [1e-4, 1e-3, 1e-2, 1e-1, 1]}),
    }
    for name, (m, grid) in cands.items():
        if grid:
            g = GridSearchCV(m, grid, cv=cv, scoring='roc_auc').fit(Xtr[B], ytr)
            best, cvs, model = {k.split('__')[1]: v for k, v in g.best_params_.items()}, float(g.best_score_), g.best_estimator_
        else:
            cvs = float(cross_val_score(m, Xtr[B], ytr, cv=cv, scoring='roc_auc').mean()); best, model = {}, m
        a, ci, _ = evaluate(model, B)
        E['other_models'][name] = {'best': best, 'cv': cvs, 'test': a, 'ci': ci}
        print(name, E['other_models'][name], flush=True)

    # ---- (3) preprocessing / feature variants for B-LR ----
    E['variants'] = {}
    base_auc, _, pbase = evaluate(pipe(B, lr()), B)
    E['variants']['baseline (median impute)'] = base_auc
    # zero-fill activity minutes (proposal: no reported activity -> 0 minutes)
    Xtr0, Xte0 = Xtr.copy(), Xte.copy()
    for Xd in (Xtr0, Xte0):
        Xd.loc[Xd.vigorous_recreational == 2, 'vigorous_minutes_per_day'] = 0
        Xd['moderate_rec_minutes'] = Xd['moderate_rec_minutes'].fillna(0)
    E['variants']['zero-fill activity minutes'] = evaluate(pipe(B, lr()), B, Xtr0, Xte0)[0]
    E['variants']['add missing indicators'] = evaluate(pipe_custom(B, lr(), add_indicator=True), B)[0]
    noeth = [c for c in B if c != 'ethnicity']
    a_noeth, _, p_noeth = evaluate(pipe(noeth, lr()), noeth)
    E['variants']['drop ethnicity'] = a_noeth
    nod = [c for c in B if c not in DIET]
    E['variants']['drop diet (7)'] = evaluate(pipe(nod, lr()), nod)[0]
    act = ['vigorous_work_activity', 'moderate_work_activity', 'vigorous_minutes_per_day', 'vigorous_recreational', 'moderate_rec_minutes', 'activity_score']
    noa = [c for c in B if c not in act]
    E['variants']['drop activity (6)'] = evaluate(pipe(noa, lr()), noa)[0]
    core = ['age', 'gender', 'bmi', 'waist_cm', 'ethnicity']
    E['variants']['5 features: age, sex, BMI, waist, ethnicity'] = evaluate(pipe(core, lr()), core)[0]
    core2 = ['age', 'gender', 'bmi', 'waist_cm']
    E['variants']['4 features: age, sex, BMI, waist'] = evaluate(pipe(core2, lr()), core2)[0]
    print(E['variants'], flush=True)

    # ---- (4) repeated random splits ----
    rep = {k: [] for k in ['B_LR', 'B_RF', 'C_LR', 'waist']}
    for s in range(20):
        a, b, ya, yb = train_test_split(X, y, test_size=0.2, stratify=y, random_state=s)
        for k, f, m in [('B_LR', B, lr()), ('B_RF', B, rf()), ('C_LR', sets['C'], lr()), ('waist', ['waist_cm'], lr())]:
            mm = pipe(f, m).fit(a[f], ya)
            rep[k].append(float(roc_auc_score(yb, mm.predict_proba(b[f])[:, 1])))
    E['repeated'] = {k: {'mean': float(np.mean(v)), 'sd': float(np.std(v)), 'min': float(np.min(v)), 'max': float(np.max(v))} for k, v in rep.items()}
    d = np.array(rep['B_LR']) - np.array(rep['B_RF'])
    E['repeated']['LR_minus_RF'] = {'mean': float(d.mean()), 'sd': float(d.std()), 'lr_wins': int((d > 0).sum())}
    d = np.array(rep['B_LR']) - np.array(rep['waist'])
    E['repeated']['LR_minus_waist'] = {'mean': float(d.mean()), 'min': float(d.min())}
    print(E['repeated'], flush=True)

    # ---- (5) calibration of B models ----
    E['calibration'] = {}
    for k, m in [('B_LR', lr()), ('B_RF', rf())]:
        mm = pipe(B, m).fit(Xtr[B], ytr)
        p = mm.predict_proba(Xte[B])[:, 1]
        fr, mp = calibration_curve(yte, p, n_bins=10, strategy='quantile')
        lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        cal = LogisticRegression(C=1e6, max_iter=5000).fit(lp.reshape(-1, 1), yte)
        E['calibration'][k] = {'brier': float(brier_score_loss(yte, p)), 'slope': float(cal.coef_[0][0]),
                               'intercept': float(cal.intercept_[0]), 'mean_pred': float(p.mean()), 'obs_rate': float(yte.mean()),
                               'curve': [mp.round(4).tolist(), fr.round(4).tolist()]}
    print({k: {a: b for a, b in v.items() if a != 'curve'} for k, v in E['calibration'].items()}, flush=True)

    # ---- (6) global vs age-specific thresholds (B-LR) ----
    oof = cross_val_predict(pipe(B, lr()), Xtr[B], ytr, cv=cv, method='predict_proba')[:, 1]
    ag_tr = pd.cut(Xtr.age, [17, 39, 59, 80], labels=['18-39', '40-59', '60+']).astype(str).values
    ag_te = pd.cut(Xte.age, [17, 39, 59, 80], labels=['18-39', '40-59', '60+']).astype(str).values
    yv, ytrv = yte.values, ytr.values
    gthr = thr_for(oof, ytrv)
    flag_g = pbase >= gthr
    flag_a = np.zeros(len(yv), bool)
    E['age_thresholds'] = {'global_thr': float(gthr), 'groups': {}}
    for g in ['18-39', '40-59', '60+']:
        t = thr_for(oof[ag_tr == g], ytrv[ag_tr == g])
        msk = ag_te == g
        flag_a[msk] = pbase[msk] >= t
        yy = yv[msk]
        E['age_thresholds']['groups'][g] = {
            'thr': float(t),
            'global_sens': float(flag_g[msk][yy == 1].mean()), 'global_spec': float(1 - flag_g[msk][yy == 0].mean()),
            'age_sens': float(flag_a[msk][yy == 1].mean()), 'age_spec': float(1 - flag_a[msk][yy == 0].mean())}
    E['age_thresholds']['overall'] = {
        'global_sens': float(flag_g[yv == 1].mean()), 'global_spec': float(1 - flag_g[yv == 0].mean()),
        'age_sens': float(flag_a[yv == 1].mean()), 'age_spec': float(1 - flag_a[yv == 0].mean()),
        'global_flagged': int(flag_g.sum()), 'age_flagged': int(flag_a.sum())}
    print(E['age_thresholds'], flush=True)

    # ---- (7) error analysis at the global threshold ----
    te = Xte.copy()
    te['y'] = yv; te['flag'] = flag_g; te['p'] = pbase
    te['hba1c'] = kept.loc[Xte.index, 'hba1c'].values
    grp = {'TP': (te.y == 1) & te.flag, 'FN': (te.y == 1) & ~te.flag, 'FP': (te.y == 0) & te.flag, 'TN': (te.y == 0) & ~te.flag}
    E['errors'] = {}
    for k, m in grp.items():
        d = te[m]
        E['errors'][k] = {'n': int(m.sum()), 'age_med': float(d.age.median()), 'bmi_med': float(d.bmi.median()),
                          'waist_med': float(d.waist_cm.median()), 'hba1c_med': float(d.hba1c.median()),
                          'pct_hba1c_ge57': float((d.hba1c >= 5.7).mean()), 'pct_age_lt40': float((d.age < 40).mean()),
                          'pct_bmi_lt25': float((d.bmi < 25).mean())}
    pos = te[te.y == 1]
    by = pos.hba1c >= 5.7
    E['errors']['sens_by_label_route'] = {'hba1c_route': float(pos[by].flag.mean()), 'n_hba1c': int(by.sum()),
                                           'criteria_only': float(pos[~by].flag.mean()), 'n_criteria': int((~by).sum())}
    E['ppv'] = float(te[te.flag].y.mean())
    E['npv'] = float(1 - te[~te.flag].y.mean())
    print(E['errors'], E['ppv'], E['npv'], flush=True)

    # ---- (8) ethnicity: subgroup sensitivity with vs without ethnicity ----
    oof_ne = cross_val_predict(pipe(noeth, lr()), Xtr[noeth], ytr, cv=cv, method='predict_proba')[:, 1]
    flag_ne = p_noeth >= thr_for(oof_ne, ytrv)
    E['ethnicity'] = {'auroc_with': base_auc, 'auroc_without': a_noeth, 'groups': {}}
    eth = Xte.ethnicity.values
    for code, name in {1: 'Mexican American', 2: 'Other Hispanic', 3: 'NH White', 4: 'NH Black', 6: 'NH Asian', 7: 'Other/multi'}.items():
        m = eth == code
        yy = yv[m]
        E['ethnicity']['groups'][name] = {'with': float(flag_g[m][yy == 1].mean()), 'without': float(flag_ne[m][yy == 1].mean()),
                                          'spec_with': float(1 - flag_g[m][yy == 0].mean()), 'spec_without': float(1 - flag_ne[m][yy == 0].mean())}
    s_w = [v['with'] for v in E['ethnicity']['groups'].values()]
    s_wo = [v['without'] for v in E['ethnicity']['groups'].values()]
    E['ethnicity']['range_with'] = [float(min(s_w)), float(max(s_w))]
    E['ethnicity']['range_without'] = [float(min(s_wo)), float(max(s_wo))]
    print(E['ethnicity'], flush=True)

    # ---- (9) logistic-regression coefficients (B) ----
    mB = pipe(B, lr()).fit(Xtr[B], ytr)
    coef = pd.Series(mB[-1].coef_[0], index=mB[0].get_feature_names_out())
    E['coef_top'] = {k: float(v) for k, v in coef.reindex(coef.abs().sort_values(ascending=False).index).head(12).items()}

    with open(f'{out}/extra.json', 'w') as fh:
        json.dump(E, fh, indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
