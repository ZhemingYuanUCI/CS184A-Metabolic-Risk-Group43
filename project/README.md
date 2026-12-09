# Can We Screen for Metabolic Risk Without a Blood Test? (CS 184A/284A, Fall 2026)

Team: Dingyi Liu, Zheming Yuan, Sunny Ahmad

## Files

- `README.md`: this file, with a one-line description of every file in `project/`.
- `requirements.txt`: Python packages needed to run the notebook and the scripts.
- `project.ipynb`: demo notebook (runs in about 5 seconds) that loads the data and saved models, shows the leakage result, the no-blood screen, the 85%-sensitivity threshold, examples of good and bad predictions, age-specific thresholds, and predictions for new adults.
- `project.html`: the same notebook exported to HTML with all cell outputs.
- `data/train.csv`: labeled data from the Kaggle challenge "Metabolic Risk Prediction — NHANES 2019–2020" (7,754 adults, 29 features + target; https://www.kaggle.com/competitions/ahoe-metabolic-risk-benchmark).
- `models/no_blood_lr.joblib`: main model, logistic regression on the 23 non-laboratory features (set B), trained on the seed-42 training split.
- `models/no_blood_rf.joblib`: random forest on the same 23 features (set B).
- `models/all_features_rf.joblib`: random forest on all 29 features (set A), kept to demonstrate label leakage.
- `models/survey_only_lr.joblib`: logistic regression on the 19 questionnaire-only features (set C).
- `models/waist_only_lr.joblib`: waist-circumference-only baseline model.
- `models/thresholds.json`: global and age-specific decision thresholds chosen on out-of-fold training predictions for 85% sensitivity.
- `results/results.json`: outputs of `src/analysis.py` (data audit, main comparison, bootstrap CIs, thresholds, subgroups, permutation importance).
- `results/extra.json`: outputs of `src/experiments.py` (tuning, other classifiers, preprocessing variants, repeated splits, calibration, age thresholds, error profiles, ethnicity ablation).
- `results/fig_data.png`: report Figure 1, label audit and prevalence/BMI by ethnicity.
- `results/fig1_pipeline.png`: report Figure 2, analysis pipeline diagram.
- `results/fig2_results.png`: report Figure 3, AUROC by feature set and ROC curves.
- `results/fig_age_thresholds.png`: report Figure 4, global vs. age-specific thresholds.
- `results/fig_importance.png`: report Figure 5, single vs. grouped permutation importance.
- `src/analysis.py`: cleaning, data/label audit, main A/B/C × LR/RF comparison, bootstrap CIs, threshold selection, subgroup metrics and permutation importance; writes `results.json`.
- `src/experiments.py`: additional experiments (grid-search tuning, naive Bayes, k-NN, MLP, preprocessing variants, 20 repeated splits, calibration, age-specific thresholds, error analysis, ethnicity ablation); writes `extra.json`.
- `src/train_models.py`: trains the five saved models and the thresholds used by the notebook.
- `src/figures.py`: draws report Figures 2 and 3 from `results.json`.
- `src/figures2.py`: draws report Figures 1, 4 and 5 from `results.json` and `extra.json`.
- `src/make_notebook.py`: generates `project.ipynb`.

## Reproducing the results

From inside `project/`:

```
cd src
python analysis.py ../data/train.csv ../results        # about 25 s
python experiments.py ../data/train.csv ../results     # about 4 min
python train_models.py ../data/train.csv ../models
python figures.py ../results
python figures2.py ../data/train.csv ../results
```

All splits use random seed 42. Results were produced with Python 3.13, scikit-learn 1.9.1, pandas 3.0.5, NumPy 2.5.3 and matplotlib 3.11.2. If the saved models cannot be loaded with a different scikit-learn version, the notebook retrains them automatically (a few seconds).
