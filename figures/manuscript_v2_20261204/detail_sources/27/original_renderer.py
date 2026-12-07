"""Render completed human CRISP results alongside the unchanged earlier CMonge case."""
import ast
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd
import cnsplots as cns

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
REPO = ROOT.parent
OLD = REPO / 'validation/independent/results'
NEW = ROOT / 'results/fergusson_crisp'
SEEDS = [11017, 22039, 33071]
MODELS = ['CMonge', 'CRISP']


def main():
    result = json.loads((NEW / 'summary.json').read_text(encoding='utf-8'))
    runtime = json.loads((ROOT / 'sources/runtime/fergusson_crisp_run_status.json').read_text(encoding='utf-8'))
    assert runtime['status'] == 'SCORED' and len(runtime['completed']) == 9
    previous = pd.read_csv(OLD / 'donor_seed_scores.csv').assign(model='CMonge')
    current = pd.read_csv(NEW / 'donor_scores.csv')
    units = pd.read_csv(NEW / 'celltype_scores.csv')
    original_units = pd.read_csv(OLD / 'unit_scores.csv')
    assert len(previous) == len(current) == 18 and len(units) == len(original_units) == 144
    agreement = units.merge(original_units, on=['fold', 'seed', 'donor', 'celltype'], validate='one_to_one')
    assert np.allclose(agreement.baseline_mse_x, agreement.baseline_mse_y, rtol=1e-12, atol=1e-14)
    assert np.array_equal(agreement.query_cells_x, agreement.query_cells_y)
    assert np.array_equal(agreement.test_cells_x, agreement.test_cells_y)
    donors = pd.concat([previous, current], ignore_index=True)
    donors['ratio'] = donors.model_mse / donors.baseline_mse
    units['ratio'] = units.model_mse / units.baseline_mse
    seed_rows = []
    for model in MODELS:
        for seed in SEEDS:
            part = donors[(donors.model == model) & (donors.seed == seed)]
            assert len(part) == part.donor.nunique() == 6
            ratio = part.model_mse.mean() / part.baseline_mse.mean()
            seed_rows.append(dict(model=model, seed=seed, ratio=ratio, gain_pct=100*(1-ratio)))
            if model == 'CRISP':
                native = next(r for r in result['seeds'] if r['seed'] == seed)
                assert np.isclose(100*(1-ratio), native['gain_pct'], atol=1e-9, rtol=1e-10)
    seed = pd.DataFrame(seed_rows)
    assert np.isfinite(donors.ratio).all() and (donors.ratio > 0).all()
    assert np.isfinite(units.ratio).all() and (units.ratio > 0).all()
    order = sorted(current.donor.unique(), key=lambda x: int(x.removeprefix('HuLN')))
    donor_codes = {name: f'D{i+1:02d}' for i, name in enumerate(order)}
    celltypes = ['B cells', 'T cells', 'CD16hi NK cells', 'CD16low NK cells',
                 'ILC3', 'HLA-DRhi ILC3', 'IL2RA+IL22+ ILC3', 'SELL+ID2hi ILC']
    short = ['B cells', 'T cells', 'CD16hi NK', 'CD16low NK', 'ILC3', 'HLA-DRhi ILC3',
             'IL2RA+IL22+ ILC3', 'SELL+ID2hi ILC']
    assert set(celltypes) == set(units.celltype)
    matrix = units.pivot_table(index='donor', columns='celltype', values='ratio', aggfunc='median').reindex(index=order, columns=celltypes)
    costs = pd.read_csv(NEW / 'recorded_costs.csv')
    assert len(costs) == 9
    source = OUT / 'source_data'
    source.mkdir(exist_ok=True)
    donors.to_csv(source / 'EV04_donor_seed_scores.csv', index=False)
    seed.to_csv(source / 'EV04_seed_macro_comparison.csv', index=False)
    matrix.to_csv(source / 'EV04_CRISP_donor_celltype_median_ratio.csv')
    pd.DataFrame(dict(donor=order, display_donor=[donor_codes[d] for d in order])).to_csv(source/'EV04_donor_map.csv', index=False)
    costs.to_csv(source / 'EV04_CRISP_measured_costs.csv', index=False)
    tree = ast.parse((REPO / 'figures/manuscript_main_v1/common.py').read_text(encoding='utf-8'))
    colors = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == 'MODEL_COLORS' for t in n.targets))
    markers = {11017: 'o', 22039: '^', 33071: 's'}
    with cns.settings.context(font_family='sans-serif', font_sans_serif=['Arial'], svg_fonttype='none',
                              pdf_fonttype=42, savefig_dpi=600), plt.rc_context({
        'font.size': 8, 'axes.labelsize': 8, 'axes.labelweight': 'bold', 'axes.linewidth': .65,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'xtick.major.width': .6, 'ytick.major.width': .6}):
        mp = cns.multipanel(max_width=510, title='Paired human donors resolve model and cell-type variation')
        common = dict(width=170, height=170, pad_left=8, pad_top=14, margin_top=8)
        a = mp.panel('A', margin_left=12, margin_right=16, margin_bottom=65, **common)
        b = mp.panel('B', margin_left=0, margin_right=14, margin_bottom=65, **common)
        c = mp.panel('C', margin_left=12, margin_right=16, margin_bottom=115, below='A', **common)
        d = mp.panel('D', margin_left=0, margin_right=26, margin_bottom=115, below='B', **common)
        for ax, title in [(a, 'Paired study and recorded resources'), (b, 'Cohort predictions across seeds'),
                          (c, 'Six donor-level comparisons'), (d, 'CRISP: donor × cell type')]:
            ax.set_title(title, loc='left', fontsize=8, fontweight='bold', pad=9)
            ax.spines[['top', 'right']].set_visible(False)
        a.axis('off')
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        for x, title, color in [(0, 'Train', '#DCEAE5'), (.35, 'Validation', '#E6E2ED'), (.70, 'Test', '#E0E8F1')]:
            a.add_patch(FancyBboxPatch((x, .77), .29, .20, boxstyle='round,pad=0.005,rounding_size=.015',
                                      facecolor=color, edgecolor='#B6BEC2', lw=.65, clip_on=False))
            a.text(x+.145, .91, title, ha='center', fontsize=6.6, fontweight='bold')
            a.text(x+.145, .81, '2 donors', ha='center', fontsize=8, fontweight='bold')
        a.text(0, .67, '6 donors · control / LMQ paired within donor', fontsize=7, fontweight='bold')
        a.text(0, .57, '8 cell types · 3 rotating folds · all cells retained', fontsize=6.8)
        a.text(0, .43, 'Recorded CRISP resources (9 fits; medians)', fontsize=6.8, fontweight='bold')
        metrics = [
            ('Native scGPT encoding', f'{costs.cold_encoding_charge_seconds.median():.1f} s'),
            ('CPU head fit wall*', f'{costs.training_seconds.median():.1f} s'),
            ('Inference + NPZ', f'{costs.inference_seconds.median():.2f} s'),
            ('Head / feature host RSS', f'{costs.peak_rss_kib.median()/1024**2:.2f} / {costs.feature_process_peak_rss_kib.median()/1024**2:.2f} GiB'),
            ('Allocated NPU peak', f'{costs.feature_peak_npu_allocated_bytes.median()/1024**2:.1f} MiB')]
        for i, (name, value) in enumerate(metrics):
            y = .335-i*.085
            a.text(0, y, name, fontsize=6.4, color='#526873')
            a.text(.99, y, value, fontsize=6.6, ha='right')
        a.text(0, -.13, '*Includes setup / validation; encoding charged per fit\nFeature: Ascend910B4 · head: CPU8',
               fontsize=6, color='#657B85')

        for i, model in enumerate(MODELS):
            part = seed[seed.model == model]
            b.plot([part.ratio.min(), part.ratio.max()], [i, i], c=colors[model], lw=1.6)
            for j, s in enumerate(SEEDS):
                row = part[part.seed == s].iloc[0]
                b.scatter(row.ratio, i+(j-1)*.13, c=colors[model], marker=markers[s], s=27,
                          edgecolors='white', lw=.55, zorder=3)
        b.axvline(1, c='#6B7C85', ls=(0, (3, 2)), lw=.8)
        lower = min(.95, seed.ratio.min()*.88)
        upper = max(1.05, seed.ratio.max()*1.12)
        b.set_xscale('log')
        b.set_xlim(lower, upper)
        b.set_ylim(1.65, -.65)
        b.set_yticks([0, 1], ['CMonge (earlier)', 'CRISP'], fontweight='bold')
        b.set_xlabel('MSE / strong baseline (×)')
        ticks = [v for v in [.5, .8, .9, 1, 1.2, 1.4, 1.6, 1.8, 2, 3, 5, 10] if lower <= v <= upper]
        b.xaxis.set_major_locator(FixedLocator(ticks))
        b.xaxis.set_minor_locator(NullLocator())
        b.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:g}'))
        b.grid(axis='x', c='#E4EAEC', lw=.5)
        b.set_axisbelow(True)
        b.legend(handles=[Line2D([], [], ls='', marker=markers[s], c='#657780', ms=4, label=str(s)) for s in SEEDS],
                 loc='upper left', fontsize=6.2, frameon=False, handletextpad=.3)
        b.text(0, -.22, 'Identical source panels, test units and strong baseline\nEarlier CMonge outcomes were known before CRISP',
               transform=b.transAxes, fontsize=6, color='#657B85')

        for i, donor in enumerate(order):
            for j, model in enumerate(MODELS):
                part = donors[(donors.donor == donor) & (donors.model == model)]
                x = i+(j-.5)*.20
                c.plot([x, x], [part.ratio.min(), part.ratio.max()], c=colors[model], lw=1, alpha=.7)
                for k, s in enumerate(SEEDS):
                    row = part[part.seed == s].iloc[0]
                    c.scatter(x+(k-1)*.025, row.ratio, c=colors[model], s=17, marker=markers[s],
                              edgecolors='white', lw=.4, zorder=3)
        c.axhline(1, c='#6B7C85', ls=(0, (3, 2)), lw=.7)
        c.set_yscale('log')
        c.set_ylim(min(.8, donors.ratio.min()*.85), max(1.2, donors.ratio.max()*1.2))
        c.set_xticks(range(6), [donor_codes[n] for n in order], fontsize=6.8)
        c.set_xlabel('Paired human donor')
        c.set_ylabel('Donor MSE / baseline (×)')
        ticks = [v for v in [.25, .5, .8, 1, 1.5, 2, 3, 4, 5, 10] if c.get_ylim()[0] <= v <= c.get_ylim()[1]]
        c.yaxis.set_major_locator(FixedLocator(ticks))
        c.yaxis.set_minor_locator(NullLocator())
        c.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:g}'))
        c.grid(axis='y', c='#E4EAEC', lw=.5)
        c.set_axisbelow(True)
        c.legend(handles=[Line2D([], [], color=colors[m], marker='o', ms=3, lw=1, label=m) for m in MODELS],
                 loc='upper left', fontsize=6.3, frameon=False, handlelength=1.2)
        c.text(0, -.25, 'Markers: computational seeds; lines: their range\nEight cell types averaged equally within each donor',
               transform=c.transAxes, fontsize=6, color='#657B85')

        logs = np.log2(matrix.to_numpy())
        extent = max(.2, float(np.max(np.abs(logs))))
        cmap = LinearSegmentedColormap.from_list('human_ratio', ['#247F91', '#F7F8F6', '#BA5A4E'])
        norm = TwoSlopeNorm(vmin=-extent, vcenter=0, vmax=extent)
        heat = d.pcolormesh(np.arange(9), np.arange(7), logs, cmap=cmap, norm=norm,
                            edgecolors='white', lw=.65, rasterized=False)
        d.set_xlim(0, 8)
        d.set_ylim(6, 0)
        d.set_xticks(np.arange(8)+.5, short, rotation=48, ha='right', fontsize=6)
        d.set_yticks(np.arange(6)+.5, [donor_codes[n] for n in order], fontsize=6.8)
        d.tick_params(length=0)
        d.spines[:].set_visible(False)
        for i in range(6):
            for j in range(8):
                value = matrix.iloc[i, j]
                label = f'{value:.2f}' if value < 10 else f'{value:.0f}'
                d.text(j+.5, i+.5, label, ha='center', va='center', fontsize=6,
                       c='white' if abs(logs[i, j])/extent > .63 else '#2B3D46')
        cb = mp.fig.colorbar(heat, cax=d.inset_axes([1.035, .02, .035, .96]))
        if cb.solids is not None:
            cb.solids.set_rasterized(False)
        ticks = [v for v in [.125, .25, .5, 1, 2, 4, 8, 16, 32, 64, 128] if abs(np.log2(v)) <= extent]
        cb.set_ticks(np.log2(ticks), labels=[f'{x:g}×' for x in ticks])
        cb.ax.tick_params(labelsize=6, length=2, width=.4)
        cb.outline.set_linewidth(.45)
        cb.ax.set_title('Error', fontsize=6, pad=5)
        d.text(0, -.49, 'Median of three seeds within each donor–cell type\nSix donors; shared study and dependent CV folds',
               transform=d.transAxes, fontsize=6, color='#657B85')
        mp.fig.canvas.draw()
        for suffix in ['pdf', 'svg', 'png']:
            cns.savefig(OUT / f'EV04_external_paired_human_donors.{suffix}', fig=mp.fig, dpi=600, bbox_inches=None)
        plt.close(mp.fig)
    files = [NEW / n for n in ['summary.json', 'donor_scores.csv', 'celltype_scores.csv', 'baseline_selection.json', 'recorded_costs.csv']]
    files += [OLD / n for n in ['donor_seed_scores.csv', 'unit_scores.csv', 'seed_summary.csv']]
    manifest = dict(figure='EV04', models=MODELS, new_native_fits=9, earlier_context_fits=9,
                    independent_donors=6, celltypes=8, seeds=SEEDS,
                    transformations='Unchanged scores; cohort macro MSE ratios; within-unit medians over computational seeds; measured fit-cost medians. No new fits, tests, resampling or model selection.',
                    exposure='Original CMonge outcomes on this study already known. CRISP input/resource protocol frozen before any CRISP fitting. Official scGPT pretraining overlap unknown.',
                    cost_scope='CRISP native512D scGPT preparation on Ascend, full native PertAE head on CPU8. Measured full native encoding charged each fit, even cached; head fit wall includes setup and validation; inference includes NPZ writing. Host RSS and allocated NPU peak are distinct; no hardware-normalized rank.',
                    sources={str(p.relative_to(REPO)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (OUT / 'EV04_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(figure='EV04', new_fits=9, earlier_context_fits=9, donors=6, files=['PDF', 'SVG', 'PNG'])))


if __name__ == '__main__':
    main()
