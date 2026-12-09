"""Make report figures from results.json. Usage: python figures.py <out_dir>"""
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

for f in fm.findSystemFonts():
    if 'Inter' in f:
        fm.fontManager.addfont(f)
plt.rcParams.update({'font.family': 'Inter', 'font.size': 8.5, 'axes.titlesize': 9, 'axes.titleweight': 'bold',
                     'axes.edgecolor': '#c9ced6', 'axes.labelcolor': '#444b55', 'xtick.color': '#444b55',
                     'ytick.color': '#444b55', 'axes.titlelocation': 'left', 'axes.titlepad': 8})
BLUE, ORANGE, AQUA, GRAY, INK, MUTED, GRID = '#257de0', '#f47230', '#00b894', '#9aa3ad', '#191919', '#666666', '#e6e9ee'

out = sys.argv[1]
R = json.load(open(f'{out}/results.json'))


def clean(ax, grid='y'):
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    if grid:
        getattr(ax, f'{grid}axis').grid(True, color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)


# ---------------- Figure 1: pipeline ----------------
fig, ax = plt.subplots(figsize=(6.5, 1.25), dpi=300)
ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis('off')
boxes = [
    ('Data', 'train.csv\n7,754 adults\n29 features'),
    ('Clean', 'codes → NaN\ndrop 983 rows\nwithout HbA1c'),
    ('Split', '80/20 stratified\nseed 42\n5,416 / 1,355'),
    ('Feature sets', 'A: all (29)\nB: no blood (23)\nC: survey (19)'),
    ('Models', 'LR, RF (tuned)\n+ NB, k-NN,\nneural net'),
    ('Threshold', 'OOF ≥85%\nsensitivity\nglobal / by age'),
    ('Evaluate', 'AUROC + CI\n20 re-splits\nsubgroups'),
]
w, gap = 12.6, 1.95
for i, (title, body) in enumerate(boxes):
    x = i * (w + gap)
    hl = title == 'Feature sets'
    ax.add_patch(FancyBboxPatch((x, 2), w, 26, boxstyle='round,pad=0,rounding_size=1.2',
                                fc='#eaf2fc' if hl else '#f5f6f8', ec=BLUE if hl else '#c9ced6', lw=0.8))
    ax.text(x + w / 2, 25.0, title, ha='center', va='top', fontsize=6.8, fontweight='bold', color=INK)
    ax.text(x + w / 2, 18.8, body, ha='center', va='top', fontsize=5.7, color='#333a44', linespacing=1.35)
    if i < len(boxes) - 1:
        ax.annotate('', xy=(x + w + gap - 0.2, 15), xytext=(x + w + 0.2, 15),
                    arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=0.8, mutation_scale=7))
fig.savefig(f'{out}/fig1_pipeline.png', bbox_inches='tight', facecolor='white')
plt.close(fig)

# ---------------- Figure 2: AUROC by feature set + ROC ----------------
M = R['models']
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.65), dpi=300, gridspec_kw={'width_ratios': [1.05, 1]})
sets = ['A', 'B', 'C']
labels = ['A\nall (29)', 'B\nno blood (23)', 'C\nsurvey only (19)']
bw = 0.36
for j, (mn, col, name) in enumerate([('LR', BLUE, 'Logistic regression'), ('RF', ORANGE, 'Random forest')]):
    xs = [i + (j - 0.5) * (bw + 0.03) for i in range(3)]
    vals = [M[f'{s}_{mn}']['auroc'] for s in sets]
    lo = [v - M[f'{s}_{mn}']['auroc_ci'][0] for s, v in zip(sets, vals)]
    hi = [M[f'{s}_{mn}']['auroc_ci'][1] - v for s, v in zip(sets, vals)]
    a1.bar(xs, [v - 0.5 for v in vals], bottom=0.5, width=bw, color=col, label=name, edgecolor='white', lw=0.6)
    a1.errorbar(xs, vals, yerr=[lo, hi], fmt='none', ecolor='#333a44', elinewidth=0.7, capsize=1.8)
    for x, v, h in zip(xs, vals, hi):
        a1.text(x, v + h + 0.008, f'{v:.3f}', ha='center', va='bottom', fontsize=6.3, color=INK)
wv = M['waist_only']['auroc']
a1.axhline(wv, color=AQUA, lw=1, ls=(0, (4, 2)), label=f'Waist only (LR) {wv:.3f}')
a1.set_xticks(range(3)); a1.set_xticklabels(labels, fontsize=7)
a1.set_ylim(0.5, 1.06); a1.set_ylabel('Held-out AUROC')
a1.legend(frameon=False, fontsize=6.6, loc='upper right', bbox_to_anchor=(1.0, 1.03), ncol=1)
a1.set_title('(a) AUROC by feature set (95% bootstrap CI)')
clean(a1)

for key, col, name in [('B_LR', BLUE, 'No-blood LR'), ('B_RF', ORANGE, 'No-blood RF'), ('waist_only', AQUA, 'Waist only')]:
    fpr, tpr = M[key]['roc']
    a2.plot(fpr, tpr, color=col, lw=1.3, label=f'{name} ({M[key]["auroc"]:.3f})')
a2.plot([0, 1], [0, 1], color=GRAY, lw=0.7, ls=':')
t = R['threshold']['0.85']
a2.scatter([1 - t['spec']], [t['sens']], s=26, color=BLUE, edgecolor='white', lw=1.2, zorder=5)
a2.annotate(f"85% target:\nsens {t['sens']:.1%}, spec {t['spec']:.1%}", xy=(1 - t['spec'], t['sens']),
            xytext=(0.47, 0.5), fontsize=6.3, color=INK,
            arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6))
a2.set_xlabel('False positive rate (1 − specificity)'); a2.set_ylabel('Sensitivity')
a2.set_xlim(0, 1); a2.set_ylim(0, 1.01)
a2.legend(frameon=False, fontsize=6.6, loc='lower right')
a2.set_title('(b) ROC curves, no-blood models')
clean(a2, grid='both' if False else 'y')
fig.tight_layout(w_pad=2)
fig.savefig(f'{out}/fig2_results.png', bbox_inches='tight', facecolor='white')
plt.close(fig)

# ---------------- Figure 3: age groups + grouped importance ----------------
S = R['subgroups']
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.75), dpi=300, gridspec_kw={'width_ratios': [0.9, 1.1]})
ages = ['18-39', '40-59', '60+']
bw = 0.36
for j, (metric, col, name) in enumerate([('sens', BLUE, 'Sensitivity'), ('spec', ORANGE, 'Specificity')]):
    xs = [i + (j - 0.5) * (bw + 0.03) for i in range(3)]
    vals = [S[f'age_group:{a}'][metric] for a in ages]
    lo = [v - S[f'age_group:{a}'][f'{metric}_ci'][0] for a, v in zip(ages, vals)]
    hi = [S[f'age_group:{a}'][f'{metric}_ci'][1] - v for a, v in zip(ages, vals)]
    a1.bar(xs, vals, width=bw, color=col, label=name, edgecolor='white', lw=0.6)
    a1.errorbar(xs, vals, yerr=[lo, hi], fmt='none', ecolor='#333a44', elinewidth=0.7, capsize=1.8)
    for x, v, h in zip(xs, vals, hi):
        a1.text(x, v + h + 0.015, f'{v:.0%}', ha='center', va='bottom', fontsize=6.3, color=INK)
a1.axhline(0.85, color=GRAY, lw=0.8, ls=(0, (4, 2)), label='85% target')
a1.set_xticks(range(3))
a1.set_xticklabels([f"{a.replace('-', '–')}\nn={S[f'age_group:{a}']['n']}\nAUROC {S[f'age_group:{a}']['auroc']:.2f}" for a in ages], fontsize=6.4)
a1.set_ylim(0, 1.15); a1.set_yticks([0, .25, .5, .75, 1]); a1.set_yticklabels(['0', '25%', '50%', '75%', '100%'])
a1.legend(frameon=False, fontsize=6.4, loc='upper left', ncol=3, bbox_to_anchor=(0, 1.05), handlelength=1.6, columnspacing=1.0)
a1.set_title('(a) One global threshold, by age group')
clean(a1)

G = sorted(R['perm_grouped'].items(), key=lambda x: x[1][0])
names = [k for k, _ in G]
vals = [v[0] for _, v in G]
cols = [GRAY if k == 'Diet (7)' else BLUE for k in names]
bars = a2.barh(range(len(G)), vals, color=cols, height=0.66, edgecolor='white', lw=0.6)
for i, v in enumerate(vals):
    a2.text(v + 0.0009, i, f'{v:.3f}', va='center', fontsize=6.2, color=INK)
cal = R['perm_single']['calories']
a2.set_yticks(range(len(G)))
a2.set_yticklabels([n.replace('Diet (7)', 'Diet, 7 shuffled together') for n in names], fontsize=6.6)
a2.set_xlim(0, 0.078); a2.set_xlabel('Drop in held-out AUROC when shuffled')
a2.text(0.077, 1.0, f'calories shuffled alone: {cal:.3f}\n(collinear with carbs and fat)',
        ha='right', va='center', fontsize=6.2, color=MUTED)
a2.set_title('(b) Grouped permutation importance (no-blood LR)')
clean(a2, grid='x')
fig.tight_layout(w_pad=2)
fig.savefig(f'{out}/fig3_subgroups_importance.png', bbox_inches='tight', facecolor='white')
plt.close(fig)
print('ok')
