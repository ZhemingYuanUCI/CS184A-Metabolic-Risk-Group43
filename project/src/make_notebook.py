"""Write project.ipynb (demo notebook). Usage: python make_notebook.py <path/to/project.ipynb>"""
import sys

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s))  # noqa: E731

md("""# Can We Screen for Metabolic Risk Without a Blood Test?
**CS 184A/284A, Fall 2026 — Dingyi Liu, Zheming Yuan, Sunny Ahmad**

This notebook demonstrates our project on the Kaggle NHANES metabolic-risk benchmark. It loads the data, loads the models we trained offline (`src/train_models.py`), and shows:

1. **Label leakage:** with lab values, a random forest reconstructs the label rule (AUROC ≈ 1.0).
2. **The no-blood screen:** models that use only questionnaire answers and body measurements.
3. **A screening threshold** set on training folds for 85% sensitivity, with a confusion matrix.
4. **Examples** where the model works well and where it fails.
5. **Age-specific thresholds**, and predictions for new (hypothetical) adults.

It runs in well under a minute. Full experiments are in `src/analysis.py` and `src/experiments.py`.""")

code("""import sys, json, time
import numpy as np, pandas as pd, joblib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
sys.path.insert(0, 'src')
from train_models import split, main as train_models

t0 = time.time()
kept, sets, Xtr, Xte, ytr, yte = split('data/train.csv')   # same cleaning and seed-42 80/20 split as the report
names = ['all_features_rf', 'no_blood_lr', 'no_blood_rf', 'survey_only_lr', 'waist_only_lr']
try:
    models = {n: joblib.load(f'models/{n}.joblib') for n in names}
except Exception as e:   # e.g. a different scikit-learn version: retrain (takes a few seconds)
    print('Could not load saved models (', type(e).__name__, ') - retraining...')
    train_models('data/train.csv', 'models')
    models = {n: joblib.load(f'models/{n}.joblib') for n in names}
thr = json.load(open('models/thresholds.json'))
print(f'Study sample: {len(kept):,} adults ({kept.target.mean():.1%} at risk); train {len(Xtr):,} / test {len(Xte):,}')
print('Feature set sizes:', {k: len(v) for k, v in sets.items()})""")

md("""## 1. The data
Each row is one adult. The label is 1 if HbA1c ≥ 5.7% **or** at least 3 of 4 metabolic-syndrome criteria are met. Because HbA1c is also a feature, the label is partly a rule computed from the inputs.""")
code("""show = ['age', 'gender', 'ethnicity', 'bmi', 'waist_cm', 'calories', 'hba1c', 'hdl_mgdl', 'triglycerides', 'target']
display(kept[show].head(6))
print('Adults with HbA1c >= 5.7% labeled at risk:', f"{kept.loc[kept.hba1c >= 5.7, 'target'].mean():.0%}")""")

md("""## 2. Leakage vs. the no-blood screen
Test-set AUROC for each saved model. Set A (all features) is near-perfect only because it can reconstruct the label rule.""")
code("""def predict(name, X):
    m = models[name]
    return m['model'].predict_proba(X[m['features']])[:, 1]

labels = {'all_features_rf': 'A: all 29 features, random forest (leakage reference)',
          'no_blood_lr': 'B: no blood (23), logistic regression  <- main model',
          'no_blood_rf': 'B: no blood (23), random forest',
          'survey_only_lr': 'C: survey only (19), logistic regression',
          'waist_only_lr': 'Waist circumference only (baseline)'}
P = {n: predict(n, Xte) for n in names}
print(pd.DataFrame({'model': [labels[n] for n in names], 'test AUROC': [round(roc_auc_score(yte, P[n]), 3) for n in names]}).to_string(index=False))""")
code("""fig, ax = plt.subplots(figsize=(5, 4))
for n, c in [('no_blood_lr', '#257de0'), ('no_blood_rf', '#f47230'), ('waist_only_lr', '#00b894')]:
    fpr, tpr, _ = roc_curve(yte, P[n]); ax.plot(fpr, tpr, color=c, label=f"{labels[n].split('  ')[0]} ({roc_auc_score(yte, P[n]):.3f})")
ax.plot([0, 1], [0, 1], ':', color='gray'); ax.set_xlabel('False positive rate'); ax.set_ylabel('Sensitivity')
ax.legend(fontsize=7, loc='lower right'); ax.set_title('ROC curves on the held-out test set'); plt.show()""")

md("""## 3. Screening threshold (chosen on training folds for ≥ 85% sensitivity)""")
code("""p = P['no_blood_lr']; y = yte.values
flag = p >= thr['global']
tn, fp, fn, tp = confusion_matrix(y, flag).ravel()
print(f"Threshold {thr['global']:.3f}")
print(pd.DataFrame([[tn, fp], [fn, tp]], index=['true low risk', 'true at risk'], columns=['cleared', 'flagged']))
print(f"Sensitivity {tp/(tp+fn):.1%} | Specificity {tn/(tn+fp):.1%} | PPV {tp/(tp+fp):.1%} | NPV {tn/(tn+fn):.1%}")""")

md("""## 4. Where the model works well and where it fails
HbA1c is shown for interpretation only; the no-blood model never sees it. Missed cases are typically **lean adults with prediabetes-level HbA1c**; false alarms are typically **older, heavier adults with normal labs**.""")
code("""ex = Xte[['age', 'gender', 'bmi', 'waist_cm']].copy()
ex['sex'] = ex.pop('gender').map({1: 'M', 2: 'F'})
ex['HbA1c (not used)'] = kept.loc[Xte.index, 'hba1c'].values
ex['P(at risk)'] = p.round(3); ex['flagged'] = flag; ex['true label'] = y
groups = {
    'Works well: confident and correct, at risk': ex[(ex['true label'] == 1) & ex.flagged].nlargest(3, 'P(at risk)'),
    'Works well: confident and correct, low risk': ex[(ex['true label'] == 0) & ~ex.flagged].nsmallest(3, 'P(at risk)'),
    'Fails: missed at-risk adults (false negatives)': ex[(ex['true label'] == 1) & ~ex.flagged].nsmallest(3, 'P(at risk)'),
    'Fails: false alarms (false positives)': ex[(ex['true label'] == 0) & ex.flagged].nlargest(3, 'P(at risk)'),
}
for title, d in groups.items():
    print(title); display(d)""")

md("""## 5. Age-specific thresholds
One global threshold misses young adults and over-flags older ones. Thresholds chosen per age group (on training folds, same 85% target) even this out.""")
code("""age = pd.cut(Xte.age, [17, 39, 59, 80], labels=['18-39', '40-59', '60+']).astype(str).values
flag_age = np.array([p[i] >= thr['by_age'][a] for i, a in enumerate(age)])
rows = []
for g in ['18-39', '40-59', '60+']:
    m = age == g
    for nm, f in [('global', flag), ('age-specific', flag_age)]:
        rows.append({'age': g, 'threshold': nm, 'sensitivity': f'{f[m][y[m] == 1].mean():.1%}', 'specificity': f'{1 - f[m][y[m] == 0].mean():.1%}'})
print(pd.DataFrame(rows).to_string(index=False))""")

md("""## 6. Predict for a new adult
Any feature left out is treated as missing and imputed from the training data. Ethnicity codes: 1 Mexican American, 2 Other Hispanic, 3 NH White, 4 NH Black, 6 NH Asian, 7 Other/multiracial. Sex: 1 male, 2 female.""")
code("""def screen(person):
    f = models['no_blood_lr']['features']
    X = pd.DataFrame([{c: person.get(c, np.nan) for c in f}])
    prob = models['no_blood_lr']['model'].predict_proba(X)[0, 1]
    g = '18-39' if person['age'] < 40 else ('40-59' if person['age'] < 60 else '60+')
    t = thr['by_age'][g]
    return f"P(at risk) = {prob:.2f} -> {'refer for a blood test' if prob >= t else 'no referral'} (age-specific threshold {t:.2f})"

people = {
    '55-year-old man, BMI 31, waist 108 cm': dict(age=55, gender=1, ethnicity=3, bmi=31, waist_cm=108, weight_kg=95, height_cm=175),
    '28-year-old woman, BMI 22, waist 76 cm': dict(age=28, gender=2, ethnicity=3, bmi=22, waist_cm=76, weight_kg=60, height_cm=165),
    '45-year-old Asian man, BMI 25, waist 90 cm': dict(age=45, gender=1, ethnicity=6, bmi=25, waist_cm=90, weight_kg=72, height_cm=170),
}
for k, v in people.items():
    print(f'{k}: {screen(v)}')
print(f'\\nNotebook finished in {time.time() - t0:.1f} s')""")

nb['cells'] = C
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, sys.argv[1])
print('written')
