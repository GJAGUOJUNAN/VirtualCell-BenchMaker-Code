"""Render scored mouse predictions and measured costs; no refitting or new tests."""
import ast
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd
import cnsplots as cns
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
SEEDS = [11017, 22039, 33071]
NAMES = {'CMonge': 'tcdd_cmonge', 'CPA': 'tcdd_cpa', 'CellOT': 'tcdd_cellot', 'PRnet': 'tcdd_prnet', 'chemCPA': 'tcdd_chemcpa', 'scPILOT': 'tcdd_scpilot', 'scVIDR': 'tcdd_scvidr'}
RUNTIMES = {'CPA': 'tcdd_cpa_v2_run_status.json', 'scVIDR': 'tcdd_scvidr_run_status.json', 'CellOT': 'tcdd_cellot_original_failed_status.json', 'scPILOT': 'tcdd_scpilot_run_status.json', 'chemCPA': 'tcdd_chemcpa_original_failed_status.json', 'PRnet': 'tcdd_prnet_original_failed_status.json', 'CMonge': 'tcdd_cmonge_run_status.json'}

def main():
    models = [model for model, slug in NAMES.items() if (ROOT / 'results' / slug / 'summary.json').exists()]
    assert {'CPA', 'scVIDR', 'CellOT'} <= set(models)
    rows = []
    fits = []
    seed_rows = []
    sources = []
    choices = []
    for model in models:
        folder = ROOT / 'results' / NAMES[model]
        result = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
        assert result['native_fits'] == 9
        errors = pd.read_csv(folder / 'mouse_scores.csv')
        errors['ratio'] = errors.model_mse / errors.baseline_mse
        assert len(errors) == 45 and np.isfinite(errors.ratio).all()
        errors['dose_mgkg'] = errors.condition.str.split('_').str[-1].astype(float)
        rows.append(errors)
        choices.append(json.loads((folder / 'baseline_selection.json').read_text(encoding='utf-8')))
        runtime = json.loads((ROOT / 'sources/runtime' / RUNTIMES[model]).read_text(encoding='utf-8'))
        wall = {(r['fold'], r['seed']): r['wall_seconds'] for r in runtime['completed']}
        for path in (folder / 'fit_metadata').glob('*.json'):
            fit = json.loads(path.read_text(encoding='utf-8'))
            fold = int(fit['dataset'].rsplit('F', 1)[1])
            fit.update(fold=fold, model=model, process_wall_s=wall[fold, fit['seed']])
            fits.append(fit)
        for seed in SEEDS:
            part = errors[errors.seed == seed]
            assert part.mouse.nunique() == len(part) == 15
            ratio = part.model_mse.mean() / part.baseline_mse.mean()
            original = next((r['gain_pct'] for r in result['seeds'] if r['seed'] == seed))
            assert np.isclose(100 * (1 - ratio), original, rtol=1e-10, atol=1e-09)
            seed_rows.append(dict(model=model, seed=seed, ratio=ratio, gain_pct=original, median_fold_process_wall_s=float(np.median([wall[f, seed] for f in range(3)]))))
        sources.extend((folder / name for name in ('summary.json', 'baseline_selection.json', 'mouse_scores.csv', 'recorded_costs.csv')))
    assert all((choice == choices[0] for choice in choices)), 'Shared endpoint must retain identical baseline selection'
    errors = pd.concat(rows, ignore_index=True)
    seed = pd.DataFrame(seed_rows)
    for model in models:
        assert len([r for r in fits if r['model'] == model]) == 9
    costs = []
    for model in models:
        part = [r for r in fits if r['model'] == model]

        def median(key):
            values = [r[key] for r in part if r.get(key) is not None]
            return float(np.median(values)) if len(values) == 9 else np.nan
        costs.append(dict(model=model, backend='Ascend910B4' if model == 'CPA' else 'CPU8cores', median_training_s=median('training_seconds'), median_inference_ms=1000 * median('inference_seconds'), median_peak_host_gib=median('peak_rss_kib') / 1024 ** 2, median_device_mib=median('peak_npu_allocated_bytes') / 1024 ** 2))
    costs = pd.DataFrame(costs)
    order = errors[['mouse', 'dose_mgkg', 'fold']].drop_duplicates().sort_values(['dose_mgkg', 'mouse'])
    assert len(order) == 15
    matrix = errors.pivot_table(index='mouse', columns='model', values='ratio', aggfunc='median').reindex(index=order.mouse, columns=models)
    source = OUT / 'source_data'
    source.mkdir(exist_ok=True)
    seed.to_csv(source / 'EV02_seed_performance_and_wall_time.csv', index=False)
    costs.to_csv(source / 'EV02_measured_resources.csv', index=False)
    matrix.to_csv(source / 'EV02_mouse_median_error_ratio.csv')
    order.to_csv(source / 'EV02_mouse_dose_fold_map.csv', index=False)
    tree = ast.parse((ROOT.parent / 'figures/manuscript_main_v1/common.py').read_text(encoding='utf-8'))
    colors = dict(SHARED_MODEL_COLORS)
    markers = {11017: 'o', 22039: '^', 33071: 's'}
    low = min(0.5, float(seed.ratio.min()) * 0.85)
    high = max(12, float(seed.ratio.max()) * 1.35)
    with cns.settings.context(font_family='sans-serif', font_sans_serif=['Arial'], svg_fonttype='none', pdf_fonttype=42, savefig_dpi=600, legend_fontsize=6.7, title_fontsize=8.4), plt.rc_context({'font.size': 8, 'axes.labelsize': 8, 'axes.labelweight': 'bold', 'axes.linewidth': 0.65, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6}):
        mp = cns.multipanel(max_width=510, title='External mouse predictions show model-dependent gains')
        common = dict(width=180, pad_left=8, pad_top=14, margin_top=8)
        a = mp.panel('A', height=130, margin_left=34, margin_right=35, margin_bottom=38, **common)
        b = mp.panel('B', height=130, margin_left=0, margin_right=8, margin_bottom=38, **common)
        c = mp.panel('C', height=255, margin_left=25, margin_right=44, margin_bottom=49, below='A', **common)
        d = mp.panel('D', height=120, margin_left=0, margin_right=8, margin_bottom=47, below='B', **common)
        e = mp.panel('E', height=95, margin_left=0, margin_right=8, margin_top=30, margin_bottom=18, width=180, pad_left=8, pad_top=14, below='D')
        for ax, title in ((a, 'Independent-animal dose evaluation'), (b, 'Cohort prediction error'), (c, 'Individual treated animals'), (d, 'Prediction versus recorded wall time'), (e, 'Recorded resource summary')):
            ax.set_title(title, loc='left', fontsize=8, fontweight='bold', pad=9)
        a.axis('off')
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.text(0, 0.96, '18 mice · 6 dose groups · 3 rotating folds', fontsize=7.4, fontweight='bold')
        for j, (role, color) in enumerate(zip(['Train', 'Validation', 'Test'], ['#DFE9E5', '#E8E2EC', '#E0E8F2'])):
            x = 0.24 + j * 0.25
            a.add_patch(plt.Rectangle((x, 0.23), 0.22, 0.56, facecolor=color, edgecolor='white'))
            a.text(x + 0.11, 0.83, role, ha='center', fontsize=6.8, fontweight='bold')
            for i in range(6):
                a.scatter(x + 0.11, 0.725 - i * 0.083, s=16, c='#506975', marker='o', linewidth=0)
        for i, dose in enumerate(['Vehicle', '0.1', '0.3', '1', '10', '30']):
            a.text(0.02, 0.725 - i * 0.083, dose, ha='left', va='center', fontsize=7)
        a.text(0.02, 0.15, 'Dose (mg/kg)', fontsize=6.6)
        a.text(0, 0.035, '15 treated test mice + 3 shared vehicle references', fontsize=6.7)
        a.text(0, -0.1, 'Unpaired animals · folds share mice', fontsize=6.4, color='#63737B')
        for i, model in enumerate(models):
            part = seed[seed.model == model]
            b.plot([part.ratio.min(), part.ratio.max()], [i, i], c=colors[model], lw=1.6)
            for j, number in enumerate(SEEDS):
                row = part[part.seed == number].iloc[0]
                b.scatter(row.ratio, i + (j - 1) * 0.28, s=21, c=colors[model], marker=markers[number], edgecolors='white', lw=0.5, zorder=3)
        b.axvline(1, c='#65737A', ls=(0, (3, 2)), lw=0.8)
        b.set_xscale('log')
        b.set_xlim(low, high)
        b.set_ylim(len(models) - 0.35, -0.65)
        b.set_yticks(range(len(models)), models, fontweight='bold')
        b.set_xlabel('MSE / strong baseline (×)')
        b.xaxis.set_major_locator(FixedLocator([v for v in [0.5, 1, 2, 5, 10, 20, 50, 100, 1000] if low <= v <= high]))
        b.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:g}'))
        b.spines[['top', 'right']].set_visible(False)
        b.grid(axis='x', lw=0.45, c='#E2E7E9')
        b.set_axisbelow(True)
        handles = [Line2D([], [], ls='', marker=markers[s], ms=4, c='#5C6B73', label=str(s)) for s in SEEDS]
        b.legend(handles=handles, loc='upper right', ncol=1, fontsize=6.2, frameon=False, handletextpad=0.2, columnspacing=0.55, borderpad=0)
        logs = np.log2(matrix.to_numpy())
        norm = TwoSlopeNorm(vmin=min(-1, float(logs.min())), vcenter=0, vmax=max(1, float(logs.max())))
        cmap = LinearSegmentedColormap.from_list('benefit_to_error', [SHARED_GOOD, '#FAFAF8', SHARED_BAD])
        mesh = c.pcolormesh(np.arange(len(models) + 1), np.arange(16), logs, cmap=cmap, norm=norm, edgecolors='white', linewidth=0.6, rasterized=False)
        c.invert_yaxis()
        c.set_xticks(np.arange(len(models)) + 0.5, models, rotation=35, ha='right', fontsize=7, fontweight='bold')
        c.set_yticks(np.arange(15) + 0.5, [f'{r.mouse} / {r.dose_mgkg:g}' for r in order.itertuples()], fontsize=6.5)
        c.tick_params(length=0)
        c.spines[:].set_visible(False)
        c.set_xlabel('Mouse / mg/kg · median over 3 seeds', fontsize=6.8, labelpad=9)
        for i in range(15):
            for j in range(len(models)):
                value = matrix.iloc[i, j]
                c.text(j + 0.5, i + 0.5, f'{value:.2f}' if value < 10 else f'{value:.0f}', ha='center', va='center', fontsize=6.3, color='white' if norm(logs[i, j]) < 0.18 or norm(logs[i, j]) > 0.8 else '#263D48')
        doses = order.dose_mgkg.to_numpy()
        for i in range(1, 15):
            if doses[i] != doses[i - 1]:
                c.axhline(i, color='#9BA9AF', lw=1.2)
        cb = mp.fig.colorbar(mesh, cax=c.inset_axes([1.04, 0.01, 0.038, 0.98]))
        if cb.solids is not None:
            cb.solids.set_rasterized(False)
        ticks = [v for v in [0.25, 0.5, 1, 2, 5, 10, 20, 50, 100] if norm.vmin <= np.log2(v) <= norm.vmax]
        cb.set_ticks(np.log2(ticks), labels=[f'{v:g}×' for v in ticks])
        cb.ax.tick_params(labelsize=6, length=2, width=0.4)
        cb.outline.set_linewidth(0.45)
        cb.ax.set_title('Error', fontsize=6.4, pad=5)
        for model in models:
            part = seed[seed.model == model]
            for number in SEEDS:
                row = part[part.seed == number].iloc[0]
                d.scatter(row.median_fold_process_wall_s, row.ratio, s=29, c=colors[model], marker=markers[number], edgecolors='white', lw=0.5, zorder=3)
        d.legend(handles=[Line2D([], [], ls='', marker='o', ms=4, c=colors[m], label=m) for m in models], loc='upper left', frameon=False, fontsize=6.3, handletextpad=0.3, borderpad=0.2)
        d.axhline(1, c='#7E8C92', ls=(0, (3, 2)), lw=0.7)
        d.set_xscale('log')
        d.set_yscale('log')
        d.set_ylim(low, high)
        d.set_xlim(seed.median_fold_process_wall_s.min() * 0.65, seed.median_fold_process_wall_s.max() * 1.35)
        d.set_xlabel('Median original fit process time (s)', fontsize=7.1)
        d.set_ylabel('MSE / baseline (×)', fontsize=7.1)
        d.yaxis.set_major_locator(FixedLocator([v for v in [0.5, 1, 2, 5, 10, 20, 50, 100, 1000] if low <= v <= high]))
        d.yaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:g}'))
        d.xaxis.set_major_locator(FixedLocator([v for v in [30, 60, 100, 300, 1000, 2000] if d.get_xlim()[0] <= v <= d.get_xlim()[1]]))
        d.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:g}'))
        d.grid(c='#E2E7E9', lw=0.45)
        d.set_axisbelow(True)
        d.spines[['top', 'right']].set_visible(False)
        d.text(0, -0.38, 'CPA: Ascend910B4 · others: 8 CPU cores', transform=d.transAxes, fontsize=6.1, color='#62737C')
        e.axis('off')
        e.set_xlim(0, 1)
        e.set_ylim(0, 1)
        columns = [0.01, 0.43, 0.7, 0.99]
        for x, label, ha in zip(columns, ['Model', 'Train (s)', 'Infer* (ms)', 'Host (GiB)'], ['left', 'right', 'right', 'right']):
            e.text(x, 0.91, label, ha=ha, fontsize=6.4, fontweight='bold')
        e.axhline(0.82, c='#AEBAC0', lw=0.5)
        for i, model in enumerate(models):
            row = costs[costs.model == model].iloc[0]
            y = 0.7 - i * (0.64 / max(1, len(models) - 1))
            values = [model] + ['—' if not np.isfinite(v) else f'{v:.2f}' for v in (row.median_training_s, row.median_inference_ms, row.median_peak_host_gib)]
            for x, label, ha in zip(columns, values, ['left', 'right', 'right', 'right']):
                e.text(x, y, label, ha=ha, fontsize=6.3, color=colors[model] if x == columns[0] else '#354C58', fontweight='bold' if x == columns[0] else 'normal')
        mp.fig.canvas.draw()
        for suffix in ('pdf', 'svg', 'png'):
            cns.savefig(OUT / f'EV02_external_mouse_prediction_and_cost.{suffix}', fig=mp.fig, dpi=600, bbox_inches=None)
        plt.close(mp.fig)
    manifest = dict(figure='EV02', models=models, cnsplots_version=cns.__version__, independent_animals=18, treated_test_animals=15, shared_vehicle_references=3, seeds=SEEDS, native_fits=9 * len(models), transformation='Seed macro MSE ratios; mouse medians across seeds; medians of measured fit costs. No new test, fit, confidence interval, bootstrap or data selection.', exposure='TCDD source study used in scVIDR development; scVIDR result is not developer-blind independent validation.', cost_scope='CPA Ascend and other native CPU paths are different backends. Original process wall time includes fit setup and validation. CellOT,chemCPA,PRnet original wall times end at loader/provenance exceptions; exact validation-selected weights recovered with zero updates. Missing training-only time and training peak RSS remain blank. Inference*: original successful native intervals include prediction NPZ writing; recovered intervals time prediction compute only, excluding checkpoint loading and archive writing. These are reported intervals, not a standardized inference-speed benchmark. PRnet original training RNG not saved; native stochastic inference restarted once at its original seed. No baseline time invented; no cross-hardware Pareto claim.', sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (OUT / 'EV02_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(dict(figure='EV02', models=models, files=['PDF', 'SVG', 'PNG'])))
if __name__ == '__main__':
    main()