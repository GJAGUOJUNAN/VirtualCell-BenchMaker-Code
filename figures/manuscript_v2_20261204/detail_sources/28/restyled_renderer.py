"""External genetic prediction: frozen cohort, seeds, animals and target variation."""
import argparse, json
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np, pandas as pd, cnsplots as cns
from common_plot import ROOT, OUT, MODELS, SEEDS, COLORS, style, load, tidy, model_ticks, heatmap, save

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--allow-partial', action='store_true')
    args = ap.parse_args()
    fits, animal, target, cost, panel = load(args.allow_partial)
    source = OUT / 'source_data'
    source.mkdir(exist_ok=True)
    fits.to_csv(source / 'EVG01_seed_scores.csv', index=False)
    animal.to_csv(source / 'EVG01_mouse_scores.csv', index=False)
    target.to_csv(source / 'EVG01_target_scores.csv', index=False)
    with style():
        mp = cns.multipanel(max_width=510, title='Genetic response prediction in eight held-out mice')
        common = dict(width=180, pad_left=8, pad_top=14, margin_top=10)
        a = mp.panel('A', height=125, margin_left=12, margin_right=20, margin_bottom=55, **common)
        b = mp.panel('B', height=125, margin_left=0, margin_right=10, margin_bottom=55, **common)
        c = mp.panel('C', height=115, margin_left=12, margin_right=20, margin_bottom=108, below='A', **common)
        d = mp.panel('D', height=115, margin_left=0, margin_right=10, margin_bottom=108, below='B', **common)
        for ax, title in [(a, 'Animal-disjoint validation'), (b, 'Cohort prediction across seeds'), (c, 'Variation across test mice'), (d, 'Variation across perturbations')]:
            tidy(ax, title)
        a.set(xlim=(0, 1), ylim=(0, 1))
        a.axis('off')
        a.text(0.5, 0.98, '16 mice · one Flexpool', ha='center', va='top', fontweight='bold', fontsize=9)
        for x, title, n, rows, color in [(0.015, 'Train', 6, 1728, '#B7D6CF'), (0.355, 'Validation', 2, 576, '#E6D9B9'), (0.695, 'Test', 8, 2304, '#C5D7E7')]:
            a.add_patch(Rectangle((x, 0.33), 0.29, 0.49, facecolor=color, edgecolor='white', lw=1))
            a.text(x + 0.145, 0.75, title, ha='center', va='center', fontweight='bold', fontsize=7.4)
            a.text(x + 0.145, 0.6, str(n), ha='center', va='center', fontweight='bold', fontsize=17)
            a.text(x + 0.145, 0.48, 'mice', ha='center', va='center', fontsize=7)
            a.text(x + 0.145, 0.38, f'{rows:,} cells', ha='center', va='center', fontsize=6.8)
        a.text(0.5, 0.22, '32 cells / mouse / condition', ha='center', fontsize=7.4, fontweight='bold')
        a.text(0.5, 0.1, '8 targets + non-targeting control', ha='center', fontsize=7)
        a.text(0.5, -0.015, '256 training-selected output genes', ha='center', fontsize=7, color='#576E77')
        markers = {11017: 'o', 22039: '^', 33071: 's'}
        values = fits.ratio.to_numpy()
        low = min(0.75, float(values.min()) * 0.9)
        high = max(1.65, float(values.max()) * 1.16)
        b.axvspan(low, 1, color='#E6F1EE', zorder=0)
        b.axvline(1, color='#667982', lw=0.8, ls=(0, (3, 2)))
        for i, model in enumerate(MODELS):
            rows = fits[fits.model == model]
            if rows.empty:
                b.text(0.98, i, 'pending', ha='right', va='center', transform=b.get_yaxis_transform(), fontsize=6.5, color='#8B989E')
                continue
            b.plot([rows.ratio.min(), rows.ratio.max()], [i, i], color=COLORS[model], lw=1.4)
            for j, seed in enumerate(SEEDS):
                row = rows[rows.seed == seed]
                if len(row):
                    cns.scatterplot(row.assign(row=i + (j - 1) * 0.14), x='ratio', y='row', s=23, ax=b, color=COLORS[model], marker=markers[seed], linewidth=0.45, zorder=3)
        b.set_xscale('log')
        b.set_xlim(low, high)
        b.set_ylim(5.7, -0.7)
        model_ticks(b)
        b.set_xlabel('MSE / strong baseline (×)')
        b.set_ylabel('')
        ticks = [v for v in [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 10, 20, 40, 100, 200, 500, 1000] if low <= v <= high]
        if len(ticks) > 7:
            ticks = [v for v in ticks if v in [0.5, 1, 2, 4, 10, 40, 100, 1000]]
        b.set_xticks(ticks, [f'{v:g}' for v in ticks])
        b.minorticks_off()
        b.grid(axis='x', color='#E1E7E9', lw=0.5)
        b.set_axisbelow(True)
        b.legend(handles=[Line2D([], [], ls='', marker=markers[s], ms=3.7, color='#627681', label=str(s)) for s in SEEDS], ncol=3, loc='upper center', bbox_to_anchor=(0.46, -0.24), frameon=False, fontsize=6.4, handletextpad=0.25, columnspacing=0.7, title='Training seeds; line = min–max', title_fontsize=6.3)
        mesh, _ = heatmap(c, animal, 'mouse', panel['test_mice'])
        c.set_xticks(np.arange(8) + 0.5, [m.replace('mouse', 'M') for m in panel['test_mice']])
        c.set_xlabel('Independent test mouse', labelpad=6)
        _, _ = heatmap(d, target, 'target', panel['targets'])
        d.set_xticks(np.arange(8) + 0.5, [t + ('*' if t == 'Notch4' else '') for t in panel['targets']], rotation=45, ha='right', fontstyle='italic')
        d.set_xlabel('Known perturbation target', labelpad=6)
        cb = mp.fig.colorbar(mesh, cax=c.inset_axes([0, -0.56, 1, 0.065]), orientation='horizontal', extend='both')
        cb.set_ticks([-2, -1, 0, 1, 2], labels=['≤0.25', '0.5', '1', '2', '≥4'])
        cb.set_label('Median error ratio (×; log2 colour)', fontsize=6.7, labelpad=3)
        cb.ax.tick_params(labelsize=6.5, length=2, width=0.4)
        cb.outline.set_linewidth(0.45)
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor('face')
        cb.solids.set_linewidth(0.1)
        d.text(0.5, -0.56, '● All 3 seeds improve by >1%', transform=d.transAxes, ha='center', fontsize=6.6, color='#344D58')
        if not args.allow_partial:
            mp.fig.text(0.5, 0.012, 'Eight biological test units · three computational seeds · one Flexpool', ha='center', fontsize=6.8, color='#536A74')
        save(mp.fig, 'EVG01_independent_genetic_validation', [ROOT / 'results/fit_scores.csv', ROOT / 'results/unit_scores.csv', ROOT / 'protocol/Atlas2026_cohort.json'], args.allow_partial)
if __name__ == '__main__':
    main()