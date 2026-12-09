"""Extra figures for the final report. Usage: python figures2.py <train.csv> <out_dir>"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager as fm

for f in fm.findSystemFonts():
    if 'Inter' in f:
        fm.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'Inter', 'font.size': 8.5, 'axes.titlesize': 9, 'axes.titleweight': 'bold',
                     'axes.edgecolor': '#c9ced6', 'axes.labelcolor': '#444b55', 'xtick.color': '#444b55',
                     'ytick.color': '#444b55', 'axes.titlelocation': 'left', 'axes.titlepad': 8})
BLUE, ORANGE, AQUA, GRAY, INK, MUTED, GRID = '#257de0', '#f47230', '#00b894', '#9aa3ad', '#191919', '#666666', '#e6e9ee'
LBLUE, LORANGE = '#a9cbf2', '#f9c3a6'

data, out = sys.argv[1], sys.argv[2]
R = json.load(open(f'{out}/results.json'))
E = json.load(open(f'{out}/extra.json'))


def clean(ax, grid='y'):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    if grid:
        getattr(ax, f'{grid}axis').grid(True, color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)


# ---------- data figure ----------
L = R['audit']['low_hba1c']['pos_rate_by_ncrit']
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.05), dpi=300, gridspec_kw={'width_ratios': [1, 1.15]})
ks = ['0', '1', '2', '3']
ns = [R['audit']['hba1c_ge57']] + [L[k][1] for k in ks]
labels = [f"HbA1c\u22655.7%\nn={ns[0]:,}"] + [f"{k} met\nn={n:,}" for k, n in zip(ks, ns[1:])]
rates = [R['audit']['hba1c_ge57_pos'] / R['audit']['hba1c_ge57']] + [L[k][0] / L[k][1] for k in ks]
cols = [BLUE] + [LBLUE] * 4
a1.bar(range(5), rates, color=cols, width=0.62, edgecolor='white')
for i, r_ in enumerate(rates):
    a1.text(i, r_ + 0.03, f'{r_:.0%}', ha='center', va='bottom', fontsize=6.6, color=INK)
a1.set_xticks(range(5)); a1.set_xticklabels(labels, fontsize=6.3)
a1.set_ylim(0, 1.15); a1.set_yticks([0, .5, 1]); a1.set_yticklabels(['0', '50%', '100%'])
a1.set_ylabel('Labeled at risk')
a1.axvline(0.5, color='#c9ced6', lw=0.7)
a1.set_title('(a) At-risk rate by HbA1c or criteria met')
clean(a1)

df = pd.read_csv(data)
df = df[df.hba1c.notna()]
eth = {1: 'Mexican\nAmerican', 2: 'Other\nHispanic', 3: 'NH\nWhite', 4: 'NH\nBlack', 6: 'NH\nAsian', 7: 'Other/\nmulti'}
g = df.groupby('ethnicity').agg(prev=('target', 'mean'), bmi=('bmi', 'median'), n=('target', 'size'))
xs = range(len(g))
cols = [ORANGE if k == 6 else LORANGE for k in g.index]
a2.bar(xs, g.prev, color=cols, width=0.62, edgecolor='white')
for i, (k, rw) in enumerate(g.iterrows()):
    a2.text(i, rw.prev + 0.03, f'{rw.prev:.0%}', ha='center', va='bottom', fontsize=6.6, color=INK)
    a2.text(i, 0.04, f'BMI\n{rw.bmi:.1f}', ha='center', va='bottom', fontsize=5.9, color='#3a2a20' if k == 6 else '#5a4a40')
a2.set_xticks(list(xs)); a2.set_xticklabels([eth[int(k)] for k in g.index], fontsize=6.3)
a2.set_ylim(0, 1.0); a2.set_yticks([0, .25, .5, .75]); a2.set_yticklabels(['0', '25%', '50%', '75%'])
a2.set_title('(b) Prevalence and median BMI by ethnicity')
clean(a2)
fig.tight_layout(w_pad=2.2)
fig.savefig(f'{out}/fig_data.png', bbox_inches='tight', facecolor='white')
plt.close(fig)

# ---------- age-specific thresholds (dumbbell) ----------
A = E['age_thresholds']['groups']
ages = ['18-39', '40-59', '60+']
fig, axs = plt.subplots(1, 2, figsize=(6.5, 1.75), dpi=300, sharey=True)
for ax, metric, col, lcol, title in [(axs[0], 'sens', BLUE, LBLUE, '(a) Sensitivity'), (axs[1], 'spec', ORANGE, LORANGE, '(b) Specificity')]:
    for i, a in enumerate(ages):
        gv, av = A[a][f'global_{metric}'], A[a][f'age_{metric}']
        y = len(ages) - 1 - i
        ax.plot([gv, av], [y, y], color='#c9ced6', lw=2, zorder=1)
        ax.scatter([gv], [y], s=34, facecolor='white', edgecolor=col, lw=1.4, zorder=2, label='Global threshold' if i == 0 else None)
        ax.scatter([av], [y], s=34, color=col, zorder=3, label='Age-specific threshold' if i == 0 else None)
        lo, hi = sorted([gv, av])
        ax.text(lo - 0.03, y, f'{lo:.0%}', ha='right', va='center', fontsize=6.4, color=INK)
        ax.text(hi + 0.03, y, f'{hi:.0%}', ha='left', va='center', fontsize=6.4, color=INK)
    ax.set_xlim(0.15, 1.02)
    ax.set_xticks([0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(['25%', '50%', '75%', '100%'])
    ax.set_ylim(-0.6, 2.6)
    ax.set_title(title)
    clean(ax, grid='x')
axs[0].set_yticks(range(3)); axs[0].set_yticklabels([f"Age {a.replace('-', '–')}" for a in reversed(ages)], fontsize=7)
h, l = axs[1].get_legend_handles_labels()
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='o', ls='', mfc='white', mec=MUTED, mew=1.4, ms=6), Line2D([], [], marker='o', ls='', color=MUTED, ms=6)]
fig.legend(h, ['Global threshold', 'Age-specific threshold'], loc='upper right', ncol=2, frameon=False, fontsize=6.6, bbox_to_anchor=(0.99, 1.04))
fig.tight_layout(w_pad=1.5)
fig.savefig(f'{out}/fig_age_thresholds.png', bbox_inches='tight', facecolor='white')
plt.close(fig)

# ---------- importance: single vs grouped ----------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.35), dpi=300)
names = {'calories': 'Calories', 'age': 'Age', 'bmi': 'BMI', 'waist_cm': 'Waist', 'carbs_g': 'Carbohydrate', 'fat_g': 'Fat',
         'ethnicity': 'Ethnicity', 'weight_kg': 'Weight', 'height_cm': 'Height', 'gender': 'Sex'}
single = list(R['perm_single'].items())[:9]
single = single[::-1]
diet = {'calories', 'carbs_g', 'fat_g', 'protein_g', 'sodium_mg', 'saturated_fat_g', 'protein_ratio'}
a1.barh(range(len(single)), [v for _, v in single], color=[GRAY if k in diet else BLUE for k, _ in single], height=0.66, edgecolor='white')
for i, (k, v) in enumerate(single):
    a1.text(v + 0.001, i, f'{v:.3f}', va='center', fontsize=6.2, color=INK)
a1.set_yticks(range(len(single))); a1.set_yticklabels([names.get(k, k) for k, _ in single], fontsize=6.8)
a1.set_xlim(0, 0.085); a1.set_xlabel('Drop in test AUROC')
a1.set_title('(a) One feature shuffled at a time')
clean(a1, grid='x')
G = sorted(R['perm_grouped'].items(), key=lambda x: x[1][0])
G = [x for x in G if x[0] not in ('Marital status', 'Income (poverty ratio)')]
a2.barh(range(len(G)), [v[0] for _, v in G], color=[GRAY if k == 'Diet (7)' else BLUE for k, _ in G], height=0.66, edgecolor='white')
for i, (k, v) in enumerate(G):
    a2.text(v[0] + 0.001, i, f'{v[0]:.3f}', va='center', fontsize=6.2, color=INK)
a2.set_yticks(range(len(G))); a2.set_yticklabels([k.replace('Diet (7)', 'Diet (all 7)').replace('Physical activity (6)', 'Activity (all 6)') for k, _ in G], fontsize=6.8)
a2.set_xlim(0, 0.085); a2.set_xlabel('Drop in test AUROC')
a2.set_title('(b) Correlated features shuffled together')
clean(a2, grid='x')
fig.tight_layout(w_pad=2)
fig.savefig(f'{out}/fig_importance.png', bbox_inches='tight', facecolor='white')
plt.close(fig)
print('ok')
