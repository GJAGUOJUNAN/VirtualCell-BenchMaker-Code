"""Complete fixed CellOracle case: sample-level differences alongside aggregate gain."""
import numpy as np
import cnsplots as cns
from common_completion import OUT, SEEDS, MARKERS, COLORS, style, load, tidy, roles, forest, costs, save

def main():
    fits, units, unit, cost, seeds, design = load('CellOracle')
    source = OUT / 'source_data'
    source.mkdir(exist_ok=True)
    unit.to_csv(source / 'EVN01_per_sample_error_ratios.csv', index=False)
    seeds.to_csv(source / 'EVN01_aggregate_seed_scores.csv', index=False)
    cost.to_csv(source / 'EVN01_measured_costs.csv', index=False)
    with style():
        mp = cns.multipanel(max_width=510, title='Exploratory CellOracle case using all deposited cortex libraries')
        a = mp.panel('A', width=175, height=108, margin_left=0, margin_right=25, margin_top=8, margin_bottom=66, pad_left=8, pad_top=14)
        b = mp.panel('B', width=175, height=108, margin_left=0, margin_right=15, margin_top=8, margin_bottom=66, pad_left=8, pad_top=14)
        c = mp.panel('C', width=175, height=100, margin_left=0, margin_right=25, margin_top=9, margin_bottom=65, pad_left=8, pad_top=14)
        d = mp.panel('D', width=175, height=100, margin_left=0, margin_right=24, margin_top=9, margin_bottom=65, pad_left=8, pad_top=14)
        for ax, title in [(a, 'Whole-sample blocking'), (b, 'Four held-out mutant libraries'), (c, 'Exploratory aggregate'), (d, 'Measured CPU cost')]:
            tidy(ax, title)
        roles(a, design['test_blocks'], design['validation_block'], wt_only='3')
        a.set_xlabel('Source sample block', labelpad=6)
        a.text(0.5, -0.55, '* WT only · numeric blocks are not verified sibling pairs', transform=a.transAxes, ha='center', fontsize=6.1, color='#536A74')
        order = sorted(unit.unit.unique(), key=lambda s: int(s.rsplit('_', 1)[-1]))
        labels = ['KO ' + s.rsplit('_', 1)[-1] + ('†' if s.rsplit('_', 1)[-1] in ['1', '2'] else '') for s in order]
        forest(b, unit, order, 'CellOracle', labels)
        for i, unit_id in enumerate(order):
            if unit_id.rsplit('_', 1)[-1] in ['1', '2']:
                b.axhspan(i - 0.45, i + 0.45, color='#EDF0F2', zorder=0)
        c.axvline(0, color='#6E858F', ls=(0, (3, 2)), lw=0.8)
        for i, seed in enumerate(SEEDS):
            value = float(seeds.loc[seeds.seed == seed, 'gain_percent'].iloc[0])
            c.scatter(value, i, marker=MARKERS[seed], s=35, c=COLORS['CellOracle'], edgecolors='white', linewidths=0.4)
            c.text(value + 0.9, i, f'{value:.2f}%', va='center', fontsize=7, fontweight='bold', color=COLORS['CellOracle'])
        c.set(xlim=(-0.7, 21), ylim=(2.6, -0.6))
        c.set_yticks(range(3), [str(s) for s in SEEDS], fontweight='bold')
        c.set_xticks([0, 5, 10, 15, 20])
        c.set_xlabel('MSE improvement over baseline (%)')
        c.grid(axis='x', color='#E3E9EC', lw=0.5)
        c.set_axisbelow(True)
        c.text(0.5, -0.41, '2 / 4 samples improve in every seed; 2 / 4 worsen', transform=c.transAxes, ha='center', fontsize=6.5, color='#536A74')
        costs(d, cost, 'CellOracle')
        mp.fig.text(0.5, 0.012, '† Original-study excluded low-yield KO libraries included · source QC cohort awaits review', ha='center', fontsize=6.5, color='#8A5B40')
        save(mp.fig, 'EVN01_CellOracle_Tcf4_external_case', 'CellOracle')
if __name__ == '__main__':
    main()