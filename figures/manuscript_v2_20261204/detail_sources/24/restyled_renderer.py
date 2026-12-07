"""Render the completed external donor validation; no model fitting or statistical reselection."""
import ast
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd
import cnsplots as cns
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
REPO = ROOT.parent
MODELS = ['MIOFlow', 'PROFET', 'TIGON', 'scChronos', 'scNODE']
SEEDS = [11017, 22039, 33071]

def main():
    seed = pd.read_csv(ROOT / 'results/temporal/seed_summary.csv')
    donors = pd.read_csv(ROOT / 'results/temporal/donor_scores.csv')
    costs = pd.read_csv(ROOT / 'results/temporal/recorded_costs.csv')
    runtime = json.loads((ROOT / 'sources/runtime/temporal_run_status.json').read_text())
    assert runtime['status'] == 'SCORED' and len(runtime['completed']) == 15
    assert len(seed) == 15 and len(donors) == 180 and (len(costs) == 15)
    assert not seed[['model_mse', 'baseline_mse']].isna().any().any()
    seed['ratio'] = seed.model_mse / seed.baseline_mse
    donors['ratio'] = donors.model_mse / donors.baseline_mse
    assert (donors.ratio > 0).all() and np.isfinite(donors.ratio).all()
    assert np.allclose(seed.gain_pct, 100 * (1 - seed.ratio), rtol=1e-10, atol=1e-09)
    wall = {(x['model'], x['seed']): x['process_wall_seconds'] for x in runtime['completed']}
    seed['process_wall_s'] = [wall[m, int(s)] for m, s in zip(seed.model, seed.seed)]
    seed = seed.merge(costs[['model', 'seed', 'peak_rss_kib']], on=['model', 'seed'], validate='one_to_one')
    seed['host_gib'] = seed.peak_rss_kib / 1024 ** 2
    assert np.isfinite(seed[['process_wall_s', 'host_gib']]).all().all()
    source = OUT / 'source_data'
    source.mkdir(parents=True, exist_ok=True)
    seed.to_csv(source / 'EV01_seed_performance_and_cost.csv', index=False)
    order = donors[['donor', 'pool']].drop_duplicates().sort_values(['pool', 'donor'])
    names = {name: f'D{i + 1:02d}' for i, name in enumerate(order.donor)}
    order['display_donor'] = order.donor.map(names)
    order.to_csv(source / 'EV01_donor_and_pool_map.csv', index=False)
    matrix = donors.pivot_table(index='donor', columns='model', values='ratio', aggfunc='median').reindex(index=order.donor, columns=MODELS)
    matrix.to_csv(source / 'EV01_donor_median_error_ratio.csv')
    med = seed.groupby('model')[['ratio', 'process_wall_s', 'host_gib']].median().reindex(MODELS)
    frontier = []
    for model, row in med.iterrows():
        dominated = ((med.process_wall_s <= row.process_wall_s) & (med.ratio <= row.ratio) & ((med.process_wall_s < row.process_wall_s) | (med.ratio < row.ratio))).any()
        if not dominated:
            frontier.append(model)
    tree = ast.parse((REPO / 'figures/manuscript_main_v1/common.py').read_text(encoding='utf-8'))
    colors = dict(SHARED_MODEL_COLORS)
    markers = {11017: 'o', 22039: '^', 33071: 's'}
    with cns.settings.context(font_family='sans-serif', font_sans_serif=['Arial'], svg_fonttype='none', pdf_fonttype=42, savefig_dpi=600, legend_fontsize=7, title_fontsize=8.5), plt.rc_context({'font.size': 8, 'axes.labelsize': 8, 'axes.labelweight': 'bold', 'axes.linewidth': 0.65, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6}):
        mp = cns.multipanel(max_width=510, title='Strong simple baseline leads in an external donor cohort')
        common = dict(width=180, pad_left=8, pad_top=14, margin_top=8)
        a = mp.panel('A', height=138, margin_left=33, margin_right=30, margin_bottom=35, **common)
        b = mp.panel('B', height=138, margin_left=0, margin_right=8, margin_bottom=35, **common)
        c = mp.panel('C', height=180, margin_left=16, margin_right=30, margin_bottom=55, below='A', **common)
        d = mp.panel('D', height=180, margin_left=0, margin_right=8, margin_bottom=85, below='B', **common)
        for ax, title in [(a, 'Independent donor and pool holdout'), (b, 'Prediction error across seeds'), (c, 'Donor-level error ratios'), (d, 'Observed performance–cost trade-off')]:
            ax.set_title(title, loc='left', fontsize=8.1, fontweight='bold', pad=9)
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.axis('off')
        for left, count, label, pools, color in [(0, 29, 'Training', 5, '#DCEAE5'), (0.35, 9, 'Validation', 2, '#E6E2ED'), (0.7, 12, 'Test', 3, '#E0E8F1')]:
            a.add_patch(FancyBboxPatch((left, 0.55), 0.29, 0.34, boxstyle='round,pad=0.008,rounding_size=.018', facecolor=color, edgecolor='#B6BEC2', linewidth=0.65, clip_on=False))
            a.text(left + 0.145, 0.81, label, ha='center', fontsize=7, fontweight='bold')
            a.text(left + 0.145, 0.68, str(count), ha='center', fontsize=16, fontweight='bold', color='#263B48')
            a.text(left + 0.145, 0.59, f'donors · {pools} pools', ha='center', fontsize=6.1)
        a.text(0, 0.39, 'Training stages: days 11, 30 and 52', fontsize=7.2)
        a.text(0, 0.23, 'New-donor query: day 11 → day 52', fontsize=7.2, fontweight='bold')
        a.text(0, 0.07, '3 computational seeds · 30 min training budget', fontsize=6.9, color='#485863')
        a.text(0, -0.09, 'Observed-stage prediction; no unseen-time claim', fontsize=6.5, color='#687780')
        for i, model in enumerate(MODELS):
            part = seed[seed.model == model]
            b.plot([part.ratio.min(), part.ratio.max()], [i, i], color=colors[model], linewidth=1.6, zorder=1)
            for j, number in enumerate(SEEDS):
                row = part[part.seed == number].iloc[0]
                b.scatter(row.ratio, i + (j - 1) * 0.13, s=25, marker=markers[number], c=colors[model], edgecolors='white', linewidths=0.55, zorder=3)
        b.axvline(1, color='#5B656C', linewidth=0.8, linestyle=(0, (3, 2)))
        b.set_xscale('log')
        b.set_xlim(0.75, 2300)
        b.set_ylim(4.6, -0.7)
        b.set_yticks(range(5), MODELS, fontweight='bold')
        b.set_xlabel('MSE / strong baseline (×)')
        b.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
        b.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:g}'))
        b.grid(axis='x', color='#E3E7E9', linewidth=0.5)
        b.set_axisbelow(True)
        b.spines[['top', 'right']].set_visible(False)
        b.text(0.97, 0.03, '3 seeds per model', transform=b.transAxes, ha='right', fontsize=6.4, color='#687780')
        low = min(0.5, float(matrix.min().min()))
        high = max(10, float(matrix.max().max()))
        norm = ratio_norm(vmin=low, vmax=high)
        image = c.pcolormesh(np.arange(6), np.arange(13), matrix.to_numpy(), cmap=SHARED_RATIO, norm=norm, edgecolors='white', linewidth=0.7, rasterized=False)
        c.set_ylim(12, 0)
        c.set_xlim(0, 5)
        c.set_xticks(np.arange(5) + 0.5, MODELS, rotation=42, ha='right', fontsize=7, fontweight='bold')
        c.set_yticks(np.arange(12) + 0.5, [f"{names[x.donor]} / {str(x.pool).replace('pool', 'P')}" for x in order.itertuples()], fontsize=6.5)
        c.tick_params(length=0)
        c.spines[:].set_visible(False)

        def label(value):
            return f'{value:.1f}' if value < 10 else f'{value:.0f}' if value < 1000 else f'{value / 1000:.1f}k'
        for i in range(12):
            for j in range(5):
                value = matrix.iloc[i, j]
                c.text(j + 0.5, i + 0.5, label(value), ha='center', va='center', fontsize=6.3, color='white' if norm(value) > 0.64 else '#283943')
        pool_values = order.pool.tolist()
        for index in range(1, 12):
            if pool_values[index] != pool_values[index - 1]:
                c.axhline(index, color='white', linewidth=2.5)
        cbaxis = c.inset_axes([1.035, 0.02, 0.037, 0.96])
        cb = mp.fig.colorbar(image, cax=cbaxis)
        if cb.solids is not None:
            cb.solids.set_rasterized(False)
        ticks = [v for v in [0.5, 1, 10, 100, 1000, 10000] if low <= v <= high]
        cb.set_ticks(ticks, labels=[f'{v:g}×' for v in ticks])
        cb.ax.tick_params(labelsize=6, width=0.4, length=2)
        cb.outline.set_linewidth(0.45)
        cb.ax.set_title('Error', fontsize=6.5, pad=5)
        c.set_xlabel('Median across 3 seeds', fontsize=7, labelpad=8)
        cns.scatterplot(data=seed, x='process_wall_s', y='ratio', hue='model', hue_order=MODELS, palette=colors, s=13, alpha=0.48, legend=False, ax=d)
        front = med.loc[frontier].sort_values('process_wall_s')
        d.plot(front.process_wall_s, front.ratio, color='#656D74', linewidth=1, linestyle=(0, (3, 2)), zorder=1)
        for model, row in med.iterrows():
            d.scatter(row.process_wall_s, row.ratio, s=14 + 8 * row.host_gib, c=colors[model], edgecolors='#46545D', linewidths=0.65, zorder=4)
        d.axhline(1, color='#899297', linewidth=0.7, linestyle=(0, (2, 2)))
        d.set_xscale('log')
        d.set_yscale('log')
        d.set_xlim(90, 2600)
        d.set_ylim(0.75, 2300)
        d.set_xlabel('Process wall time (s)')
        d.set_ylabel('MSE / strong baseline (×)')
        d.xaxis.set_major_locator(FixedLocator([100, 300, 1000, 2000]))
        d.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:g}'))
        d.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
        d.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:g}'))
        d.grid(color='#E4E8EA', linewidth=0.45)
        d.set_axisbelow(True)
        d.spines[['top', 'right']].set_visible(False)
        d.text(0.03, 0.97, '8 CPU cores per fit', transform=d.transAxes, ha='left', va='top', fontsize=6.5, color='#55646E')
        memory = [Line2D([], [], linestyle='', marker='o', markerfacecolor='white', markeredgecolor='#65727A', markeredgewidth=0.6, markersize=np.sqrt(14 + 8 * value), label=f'{value} GiB') for value in [1, 6, 12]]
        d.legend(handles=memory, title='Peak host RSS (bubble area)', title_fontsize=6.4, fontsize=6.2, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.28), ncol=3, columnspacing=0.7, handletextpad=0.35)
        mp.fig.canvas.draw()
        for suffix in ['pdf', 'svg', 'png']:
            cns.savefig(OUT / f'EV01_external_donor_prediction.{suffix}', fig=mp.fig, dpi=600, bbox_inches=None)
        plt.close(mp.fig)
    sources = [ROOT / 'results/temporal' / name for name in ['seed_summary.csv', 'donor_scores.csv', 'recorded_costs.csv', 'baseline_selection.json']]
    manifest = dict(figure='EV01', cnsplots_version=cns.__version__, independent_test_donors=12, test_pools=3, computational_seeds=3, native_fits=15, baseline='training_stage_mean', transformations='MSE ratios; donor median over seeds; model median cost/performance; no new testing, tuning, clustering or resampling', frontier_scope='Observed medians of these5 models only; baseline time unrecorded and not plotted as a cost point', memory='Actual process peak RSS; no invented accelerator allocation or missing resource values', seed_ratios=seed[['model', 'seed', 'ratio']].to_dict('records'), sources={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources})
    (OUT / 'EV01_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(dict(figure='EV01', models=5, native_fits=15, passed_models=0, frontier_models=frontier, files=['PDF', 'SVG', 'PNG'], source_data=str(source))))
if __name__ == '__main__':
    main()