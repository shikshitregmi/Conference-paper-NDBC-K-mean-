# ================================================================
# "From Tidy to Tangled" — FINAL POSTER FIGURES (MATCHED TO SPEC)
# ================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.datasets import load_iris
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, silhouette_samples

# ── Global style (WHITE background for all figures) ─────────
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
BG       = '#FFFFFF'            # <-- changed to white
WHITE    = '#FFFFFF'
DARK     = '#1B2A3B'
COLORS   = {'A': '#E63946', 'B': '#F4A261', 'C': '#457B9D', 'D': '#2A9D8F'}
CMAP     = 'Set2'
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.facecolor': BG,     # white
    'axes.facecolor': WHITE,
})
SAVE_DPI = 300                  # all figures at 300 DPI

print("=" * 65)
print("  GENERATING FINAL POSTER FIGURES (white bg, 300 dpi, correct names)")
print("=" * 65)

# ================================================================
# DATA PREPARATION  (unchanged)
# ================================================================
iris = load_iris()
df   = pd.DataFrame(iris.data, columns=['Sepal Len','Sepal Wid','Petal Len','Petal Wid'])
true_labels = iris.target

df_messy = df.copy()
nan_mask = np.random.rand(*df_messy.shape) < 0.10
df_messy[nan_mask] = np.nan

imputer = SimpleImputer(strategy='mean')
scaler  = MinMaxScaler()

df_A = df_messy.dropna().reset_index(drop=True)
df_B = pd.DataFrame(imputer.fit_transform(df_messy),   columns=df.columns)
df_C = pd.DataFrame(scaler.fit_transform(df_messy.dropna()), columns=df.columns)
df_D = pd.DataFrame(scaler.fit_transform(
           pd.DataFrame(imputer.fit_transform(df_messy), columns=df.columns)),
           columns=df.columns)

conditions = {
    'A': {'data': df_A, 'label': 'A: Drop\nNo Scale',   'full': 'A: Drop + No Scale',   'color': COLORS['A']},
    'B': {'data': df_B, 'label': 'B: Impute\nNo Scale', 'full': 'B: Impute + No Scale', 'color': COLORS['B']},
    'C': {'data': df_C, 'label': 'C: Drop\n+ Scaled',   'full': 'C: Drop + Scaled',     'color': COLORS['C']},
    'D': {'data': df_D, 'label': 'D: Impute\n+ Scaled', 'full': 'D: Impute + Scaled',   'color': COLORS['D']},
}

for key, c in conditions.items():
    model = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10)
    c['labels']     = model.fit_predict(c['data'])
    c['centers']    = model.cluster_centers_
    c['silhouette'] = round(silhouette_score(c['data'], c['labels']), 3)
    c['db_score']   = round(davies_bouldin_score(c['data'], c['labels']), 3)
    c['sil_samples']= silhouette_samples(c['data'], c['labels'])

print("  ✓ Data prepared and clustering complete\n")

# ================================================================
# FIGURE 1 — CLEAN vs MESSY DATASET PREVIEW
# ================================================================
print("  Generating Figure 1: Clean vs Messy Preview...")

fig1, (ax_clean, ax_messy) = plt.subplots(1, 2, figsize=(13, 4))
fig1.patch.set_facecolor(BG)

def draw_table(ax, data, title, highlight_nan=False):
    ax.axis('off')
    display = data.head(8).round(2)
    tbl = ax.table(
        cellText=display.values,
        colLabels=display.columns,
        loc='center', cellLoc='center'
    )
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.5)
    tbl.scale(1, 1.6)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor(DARK); cell.set_text_props(color='white', fontweight='bold')
        else:
            val = display.iloc[row-1, col] if col < len(display.columns) else None
            if highlight_nan and (pd.isna(val) if not isinstance(val, str) else val == 'nan'):
                cell.set_facecolor('#FFD6D6')
            else:
                cell.set_facecolor(WHITE if row % 2 == 0 else '#F0F4F8')
        cell.set_edgecolor('#E0E0E0')
    ax.set_title(title, fontweight='bold', fontsize=11, pad=10)

draw_table(ax_clean, df, 'CLEAN Dataset (Original Iris)')
draw_table(ax_messy, df_messy.head(8).copy(), 'MESSY Dataset (NaNs Injected)', highlight_nan=True)

fig1.suptitle('Figure 1 — Before & After: Clean vs Real-World Messy Data',
              fontsize=13, fontweight='bold', color=DARK)
plt.tight_layout()
plt.savefig("fig1_clean_vs_messy.png", dpi=SAVE_DPI, bbox_inches='tight')
plt.close()
print("     ✓ fig1_clean_vs_messy.png")

# ================================================================
# FIGURE 3 — MISSING VALUE HEATMAP  (renamed, was fig1)
# ================================================================
print("  Generating Figure 3: Missing Value Heatmap...")

fig3, (ax_heat, ax_bar) = plt.subplots(1, 2, figsize=(13, 4.5),
                                        gridspec_kw={'width_ratios': [3, 1]})
fig3.patch.set_facecolor(BG)

heat_data = df_messy.isnull().astype(int)
im = ax_heat.imshow(heat_data.T, aspect='auto', cmap='RdYlGn_r',
                    interpolation='none', vmin=0, vmax=1)
ax_heat.set_yticks(range(4))
ax_heat.set_yticklabels(df.columns, fontsize=9)
ax_heat.set_xlabel('Sample Index (0–149)', fontsize=9)
ax_heat.set_title('Missing Value Map per Sample', fontweight='bold', fontsize=11)
cbar = plt.colorbar(im, ax=ax_heat, shrink=0.8, ticks=[0, 1])
cbar.ax.set_yticklabels(['Present', 'Missing'], fontsize=8)

miss_pct = (df_messy.isnull().sum() / len(df_messy) * 100)
bars = ax_bar.barh(df.columns, miss_pct, color=[COLORS['A'], COLORS['B'], COLORS['C'], COLORS['D']],
                   edgecolor='white', linewidth=1)
ax_bar.set_xlabel('% Missing', fontsize=9)
ax_bar.set_title('% Missing\nper Feature', fontweight='bold', fontsize=11)
ax_bar.set_xlim(0, 25)
for bar, pct in zip(bars, miss_pct):
    ax_bar.text(pct + 0.4, bar.get_y() + bar.get_height()/2,
                f'{pct:.1f}%', va='center', fontsize=8.5, fontweight='bold')

fig3.suptitle('Figure 3 — Missing Value Analysis (10% NaN Injection)',
              fontsize=13, fontweight='bold', color=DARK)
plt.tight_layout()
plt.savefig("fig3_missing_heatmap.png", dpi=SAVE_DPI, bbox_inches='tight')
plt.close()
print("     ✓ fig3_missing_heatmap.png")

# ================================================================
# FIGURE 4 — FEATURE DISTRIBUTIONS (was fig6)
# ================================================================
print("  Generating Figure 4: Feature Distributions...")

fig4, axes = plt.subplots(2, 4, figsize=(14, 7))
fig4.patch.set_facecolor(BG)

for col_i, col in enumerate(df.columns):
    ax_top = axes[0][col_i]
    ax_top.hist(df_B[col].dropna(), bins=20, color=COLORS['B'], edgecolor='white',
                linewidth=0.6, alpha=0.85)
    ax_top.set_title(col, fontsize=9.5, fontweight='bold')
    if col_i == 0:
        ax_top.set_ylabel('Condition B\n(Imputed, No Scale)', fontsize=8.5,
                          fontweight='bold', color=COLORS['B'])
    ax_top.tick_params(labelsize=7.5)

    ax_bot = axes[1][col_i]
    ax_bot.hist(df_D[col].dropna(), bins=20, color=COLORS['D'], edgecolor='white',
                linewidth=0.6, alpha=0.85)
    if col_i == 0:
        ax_bot.set_ylabel('Condition D\n(Imputed, Scaled)', fontsize=8.5,
                          fontweight='bold', color=COLORS['D'])
    ax_bot.tick_params(labelsize=7.5)

fig4.suptitle(
    'Figure 4 — Feature Distributions Before vs After MinMax Scaling\n'
    'Top: raw cm values  |  Bottom: all features compressed to [0, 1]',
    fontsize=12, fontweight='bold', color=DARK)
plt.tight_layout()
plt.savefig("fig4_feature_distributions.png", dpi=SAVE_DPI, bbox_inches='tight')
plt.close()
print("     ✓ fig4_feature_distributions.png")

# ================================================================
# FIGURE 5a–5d — INDIVIDUAL SQUARE SCATTER PLOTS (one per condition)
# ================================================================
print("  Generating Figure 5a–5d: Per‑Condition Cluster Scatter...")

# Best silhouette for badge colour logic (green for best)
best_silhouette = max(c['silhouette'] for c in conditions.values())

for key, c in conditions.items():
    # Square figure, square axes
    fig, ax = plt.subplots(figsize=(6, 6))
    fig.patch.set_facecolor(BG)
    ax.set_aspect('equal', adjustable='datalim')   # make the data aspect ratio 1:1

    sc = ax.scatter(c['data'].iloc[:, 0], c['data'].iloc[:, 1],
                    c=c['labels'], cmap=CMAP, alpha=0.78,
                    edgecolors='white', linewidths=0.5, s=60)
    ax.scatter(c['centers'][:, 0], c['centers'][:, 1],
               marker='X', s=200, c='black', zorder=5, label='Centroid')
    ax.set_title(f'Figure 5{key.lower()} — {c["full"]}', fontsize=12, fontweight='bold', color=DARK)
    ax.set_xlabel(df.columns[0], fontsize=9)
    ax.set_ylabel(df.columns[1], fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, loc='upper right', framealpha=0.7)

    # Badge
    badge_color = '#D4EDDA' if c['silhouette'] == best_silhouette else '#E0F0FF'
    ax.text(0.03, 0.97, f"Silhouette: {c['silhouette']:.3f}\nDavies-B:   {c['db_score']:.3f}",
            transform=ax.transAxes, ha='left', va='top', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.35', facecolor=badge_color,
                      edgecolor='#457B9D', alpha=0.92), family='monospace')
    ax.text(0.97, 0.03, f"n = {len(c['data'])} rows",
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=8, color='#555555')

    plt.tight_layout(pad=1.2)
    fname = f"fig5{key.lower()}_scatter_cond_{key}.png"
    plt.savefig(fname, dpi=SAVE_DPI, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"     ✓ {fname}")

# ================================================================
# FIGURE 6 — METRICS BAR CHART (was fig4)
# ================================================================
print("  Generating Figure 6: Metric Comparison Bar Chart...")

fig6, (ax_sil, ax_db) = plt.subplots(1, 2, figsize=(12, 5))
fig6.patch.set_facecolor(BG)

bar_labels = [c['label'] for c in conditions.values()]
sil_scores = [c['silhouette'] for c in conditions.values()]
db_scores  = [c['db_score']   for c in conditions.values()]
bar_colors = [c['color']      for c in conditions.values()]

bars1 = ax_sil.bar(bar_labels, sil_scores, color=bar_colors,
                   edgecolor='white', linewidth=1.5, width=0.55)
best_sil_idx = sil_scores.index(max(sil_scores))
bars1[best_sil_idx].set_edgecolor('#FFD700'); bars1[best_sil_idx].set_linewidth(3)
ax_sil.set_ylim(0, 0.75)
ax_sil.set_ylabel('Score', fontsize=10)
ax_sil.set_title('Silhouette Score  (↑ Higher = Better)', fontweight='bold', fontsize=11)
ax_sil.axhline(0.5, color='grey', ls='--', alpha=0.6, lw=1.2, label='Score = 0.5 threshold')
ax_sil.legend(fontsize=8)
for bar, score in zip(bars1, sil_scores):
    ax_sil.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.013,
                f'{score:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10.5)

bars2 = ax_db.bar(bar_labels, db_scores, color=bar_colors,
                  edgecolor='white', linewidth=1.5, width=0.55)
best_db_idx = db_scores.index(min(db_scores))
bars2[best_db_idx].set_edgecolor('#FFD700'); bars2[best_db_idx].set_linewidth(3)
ax_db.set_ylabel('Score', fontsize=10)
ax_db.set_title('Davies-Bouldin Score  (↓ Lower = Better)', fontweight='bold', fontsize=11)
for bar, score in zip(bars2, db_scores):
    ax_db.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.013,
                f'{score:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10.5)

gold_patch = mpatches.Patch(edgecolor='#FFD700', facecolor='none', linewidth=2.5, label='[BEST] Top performer')
ax_db.legend(handles=[gold_patch], fontsize=9)

fig6.suptitle('Figure 6 — Cluster Quality Metrics Across All 4 Conditions\n(Gold border = best in each metric)',
              fontsize=12, fontweight='bold', color=DARK)
plt.tight_layout()
plt.savefig("fig6_metrics_bar.png", dpi=SAVE_DPI, bbox_inches='tight')
plt.close()
print("     ✓ fig6_metrics_bar.png")

# ================================================================
# FIGURE 7 — SILHOUETTE ANALYSIS (2×2 grid, was fig5)
# ================================================================
print("  Generating Figure 7: Silhouette Analysis...")

fig7, axes = plt.subplots(2, 2, figsize=(12, 9))
fig7.patch.set_facecolor(BG)
axes = axes.flatten()
cluster_colors = ['#4CAF50', '#2196F3', '#FF5722']

for ax, (key, c) in zip(axes, conditions.items()):
    sil_vals = c['sil_samples']
    y_lower = 10
    for i in range(3):
        vals_i = np.sort(sil_vals[c['labels'] == i])
        y_upper = y_lower + len(vals_i)
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals_i,
                         facecolor=cluster_colors[i], alpha=0.75,
                         label=f'Cluster {i+1} (n={len(vals_i)})')
        y_lower = y_upper + 5
    ax.axvline(c['silhouette'], color='red', lw=1.8, ls='--',
               label=f"Avg: {c['silhouette']:.3f}")
    ax.set_title(c['full'], fontsize=10, fontweight='bold', color=DARK)
    ax.set_xlabel('Silhouette coefficient', fontsize=8.5)
    if key in ['A', 'C']:
        ax.set_ylabel('Samples', fontsize=8.5)
    ax.set_xlim(-0.2, 1.0)
    ax.legend(fontsize=7, loc='lower right')
    ax.tick_params(labelsize=7.5)

fig7.suptitle(
    'Figure 7 — Silhouette Analysis: Per-Sample Cluster Cohesion\n'
    'Red dashed line = average silhouette score  |  Wider bars = more samples in that cluster',
    fontsize=12, fontweight='bold', color=DARK, y=1.02)
plt.tight_layout()
plt.savefig("fig7_silhouette_analysis.png", dpi=SAVE_DPI, bbox_inches='tight')
plt.close()
print("     ✓ fig7_silhouette_analysis.png")

# ================================================================
# SUMMARY
# ================================================================
best_key = max(conditions, key=lambda k: conditions[k]['silhouette'])
best     = conditions[best_key]

print("\n" + "=" * 65)
print("  ALL FIGURES SAVED (exact filenames, white bg, 300 DPI)")
print("=" * 65)
print("""
  fig1_clean_vs_messy.png          → §1 Introduction
  fig3_missing_heatmap.png         → §2.2 Simulation
  fig4_feature_distributions.png   → §2.4 Clustering
  fig5a_scatter_cond_A.png         → §3.1 Performance
  fig5b_scatter_cond_B.png         → §3.1 Performance
  fig5c_scatter_cond_C.png         → §3.1 Performance
  fig5d_scatter_cond_D.png         → §3.1 Performance
  fig6_metrics_bar.png             → §3.1 Performance
  fig7_silhouette_analysis.png     → §3.1 Performance
""")
print(f"  Scores Summary:")
print(f"  {'Condition':<28} {'Silhouette':>12}  {'Davies-Bouldin':>16}")
print("  " + "─" * 58)
for key, c in conditions.items():
    tag = "  ← BEST" if key == best_key else ""
    print(f"  {c['full']:<28} {c['silhouette']:>12.3f}  {c['db_score']:>16.3f}{tag}")