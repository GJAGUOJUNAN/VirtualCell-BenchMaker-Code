"""Fixed two-compound MAP validation in four held-out cell-line contexts."""
import numpy as np
import cnsplots as cns
from matplotlib.colors import TwoSlopeNorm
from common_completion import OUT, CMAP, NORM, COLORS, style, load, tidy, roles, forest, costs, save

def main():
    fits, units, unit, cost, seeds, design = load('MAP')
    source = OUT / 'source_data'
    source.mkdir(exist_ok=True)
    unit.to_csv(source / 'EVN02_per_plate_error_ratios.csv', index=False)
    seeds.to_csv(source / 'EVN02_aggregate_seed_scores.csv', index=False)
    cost.to_csv(source / 'EVN02_measured_costs.csv', index=False)
    context = units.groupby(['seed', 'fold', 'target'], as_index=False)[['model_mse', 'baseline_mse']].mean()
    context['ratio'] = context.model_mse / context.baseline_mse
    contexts = design['cell_lines_in_hash_order']
    drugs = design['compounds']
    matrix = context.groupby(['fold', 'target']).ratio.median().unstack().reindex(index=contexts, columns=drugs)
    context.to_csv(source / 'EVN02_context_drug_seed_ratios.csv', index=False)
    order = []
    labels = []
    for line in contexts:
        for plate in sorted(units.loc[units.fold == line, 'unit'].unique()):
            order.append(plate)
            labels.append(line + ' / ' + plate.split('-')[-1])
    with style():
        mp = cns.multipanel(max_width=510, title='Fixed-budget MAP adaptation in held-out human cell lines')
        a = mp.panel('A', width=175, height=125, margin_left=0, margin_right=25, margin_top=8, margin_bottom=70, pad_left=8, pad_top=14)
        b = mp.panel('B', width=175, height=125, margin_left=0, margin_right=15, margin_top=8, margin_bottom=70, pad_left=8, pad_top=14)
        c = mp.panel('C', width=175, height=110, margin_left=0, margin_right=25, margin_top=9, margin_bottom=100, pad_left=8, pad_top=14)
        d = mp.panel('D', width=175, height=110, margin_left=0, margin_right=24, margin_top=9, margin_bottom=100, pad_left=8, pad_top=14)
        for ax, title in [(a, 'Complete cell-line holdout'), (b, 'Eight held-out culture plates'), (c, 'Two known compounds across contexts'), (d, 'Measured CPU cost')]:
            tidy(ax, title)
        roles(a, contexts, design['validation_cell_line'])
        a.set_xlabel('Cell line', labelpad=6)
        a.text(0.5, -0.55, '2 culture plates / context · 32 cells / plate / condition', transform=a.transAxes, ha='center', fontsize=6.2, color='#536A74')
        forest(b, unit, order, 'MAP', labels)
        values = matrix.to_numpy()
        assert np.isfinite(values).all() and (values > 0).all()
        upper = max(2, int(np.ceil(np.log2(values.max()))))
        norm = TwoSlopeNorm(vmin=-2, vcenter=0, vmax=upper)
        mesh = c.pcolormesh(np.arange(3), np.arange(5), np.log2(values), cmap=CMAP, norm=norm, edgecolors='white', linewidth=1, rasterized=False)
        c.set(xlim=(0, 2), ylim=(4, 0))
        c.set_yticks(np.arange(4) + 0.5, contexts, fontweight='bold')
        c.set_xticks([0.5, 1.5], drugs, fontweight='bold')
        c.tick_params(length=0)
        c.spines[:].set_visible(False)
        for i, line in enumerate(contexts):
            for j, drug in enumerate(drugs):
                value = values[i, j]
                tone = float(norm(np.log2(value)))
                label = f'{value:.1f}×' if value >= 10 else f'{value:.2f}×'
                c.text(j + 0.5, i + 0.55, label, ha='center', va='center', fontsize=8, color='white' if tone > 0.8 or tone < 0.2 else '#2F4853')
        exponents = [-2, -1, 0, 1, 2] if upper == 2 else [-2, 0] + list(range(2, upper, 2))
        if upper > 2:
            if exponents[-1] > upper - 1.5:
                exponents.pop()
            exponents.append(upper)
        cb = mp.fig.colorbar(mesh, cax=c.inset_axes([0, -0.41, 1, 0.065]), orientation='horizontal')
        cb.set_ticks(exponents, labels=[f'{2.0 ** v:g}' for v in exponents])
        cb.set_label('Seed-median MSE ratio (×; log2; centre = 1)', fontsize=6.5, labelpad=3)
        cb.ax.tick_params(labelsize=6.3, length=2)
        cb.outline.set_linewidth(0.5)
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor('face')
        cb.solids.set_linewidth(0.1)
        costs(d, cost, 'MAP')
        epochs = cost.epochs.astype(int)
        steps = cost.steps.astype(int)
        mp.fig.text(0.5, 0.044, f'1,800 s CPU budget includes cold encoding · new native head: {epochs.min()}–{epochs.max()} epochs / {steps.min()}–{steps.max()} updates; not converged', ha='center', fontsize=6.4, color='#8A5B40')
        mp.fig.text(0.5, 0.012, 'Belinostat 0.1 μM · panobinostat 0.01 μM · 24 h · 8 culture plates / 4 cell lines · 3 seeds', ha='center', fontsize=6.5, color='#536A74')
        save(mp.fig, 'EVN02_MAP_external_chemical_contexts', 'MAP')
if __name__ == '__main__':
    main()