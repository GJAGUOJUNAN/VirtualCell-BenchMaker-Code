"""Observed-condition external generation: existing scores, biological units and actual costs."""
import ast
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd
import cnsplots as cns
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
MODELS = ['D-SPIN', 'scDiffusion']
SEEDS = [11017, 22039, 33071]
SLUGS = {'D-SPIN': 'dspin', 'scDiffusion': 'scdiffusion'}

def main():
    records = []
    summaries = []
    fit_rows = []
    sources = []
    for model in MODELS:
        slug = SLUGS[model]
        folder = ROOT / f'results/tcdd_{slug}'
        summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
        runtime = json.loads((ROOT / f'sources/runtime/tcdd_{slug}_run_status.json').read_text(encoding='utf-8'))
        assert runtime['status'] == 'SCORED' and len(runtime['completed']) == 9
        df = pd.read_csv(folder / 'mouse_scores.csv')
        assert len(df) == 45
        df['ratio'] = df.model_mse / df.baseline_mse
        df['dose_mgkg'] = df.condition.str.split('_').str[-1].astype(float)
        records.append(df)
        wall = {(r['fold'], r['seed']): r['wall_seconds'] for r in runtime['completed']}
        for path in (folder / 'fit_metadata').glob('*.json'):
            fit = json.loads(path.read_text(encoding='utf-8'))
            fold = int(fit['dataset'].rsplit('F', 1)[1])
            fit_rows.append(dict(model=model, seed=fit['seed'], fold=fold, wall_seconds=wall[fold, fit['seed']], training_seconds=fit['training_seconds'], inference_seconds=fit['inference_seconds'], peak_host_gib=fit['peak_rss_kib'] / 1024 ** 2, peak_device_mib=fit.get('peak_npu_allocated_bytes', np.nan) / 1024 ** 2))
        for seed in SEEDS:
            part = df[df.seed == seed]
            assert len(part) == part.mouse.nunique() == 15
            ratio = part.model_mse.mean() / part.baseline_mse.mean()
            gain = next((r['gain_pct'] for r in summary['seeds'] if r['seed'] == seed))
            assert np.isclose(100 * (1 - ratio), gain, atol=1e-09, rtol=1e-10)
            summaries.append(dict(model=model, seed=seed, ratio=ratio, gain_pct=gain, median_fold_wall_s=float(np.median([wall[f, seed] for f in range(3)]))))
        sources.extend((folder / name for name in ['summary.json', 'mouse_scores.csv', 'recorded_costs.csv', 'baseline_selection.json']))
    errors = pd.concat(records, ignore_index=True)
    seed = pd.DataFrame(summaries)
    fits = pd.DataFrame(fit_rows)
    assert len(fits) == 18
    baseline = errors.pivot(index=['mouse', 'seed'], columns='model', values='baseline_mse')
    assert np.array_equal(baseline[MODELS[0]], baseline[MODELS[1]])
    animal = errors.groupby(['model', 'mouse', 'dose_mgkg', 'fold'], as_index=False)[['ratio', 'gain_pct']].median()
    matched = animal.pivot(index=['mouse', 'dose_mgkg', 'fold'], columns='model', values='ratio').reset_index()
    assert len(matched) == 15
    source = OUT / 'source_data'
    source.mkdir(exist_ok=True)
    seed.to_csv(source / 'EV03_seed_performance_and_wall_time.csv', index=False)
    fits.to_csv(source / 'EV03_measured_fit_resources.csv', index=False)
    animal.to_csv(source / 'EV03_mouse_median_scores.csv', index=False)
    matched.to_csv(source / 'EV03_matched_mouse_ratios.csv', index=False)
    tree = ast.parse((ROOT.parent / 'figures/manuscript_main_v1/common.py').read_text(encoding='utf-8'))
    colors = dict(SHARED_MODEL_COLORS)
    markers = {11017: 'o', 22039: '^', 33071: 's'}
    with cns.settings.context(font_family='sans-serif', font_sans_serif=['Arial'], svg_fonttype='none', pdf_fonttype=42, savefig_dpi=600, legend_fontsize=7, title_fontsize=8.5), plt.rc_context({'font.size': 8, 'axes.labelsize': 8, 'axes.labelweight': 'bold', 'axes.linewidth': 0.65, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6}):
        mp = cns.multipanel(max_width=510, title='Conditional generators retain gains in external mice')
        common = dict(width=170, height=150, pad_left=8, pad_top=14, margin_top=8, margin_bottom=50)
        a = mp.panel('A', margin_left=8, margin_right=12, **common)
        b = mp.panel('B', margin_left=0, margin_right=22, **common)
        c = mp.panel('C', margin_left=26, margin_right=12, below='A', **common)
        d = mp.panel('D', margin_left=0, margin_right=22, below='B', **common)
        for ax, title in [(a, 'Seed-level cohort prediction'), (b, 'Same animals, different generators'), (c, 'Animal variability within each dose'), (d, 'Measured performance and cost')]:
            ax.set_title(title, loc='left', fontweight='bold', fontsize=8, pad=9)
            ax.spines[['top', 'right']].set_visible(False)
        for i, model in enumerate(MODELS):
            part = seed[seed.model == model]
            a.plot([part.ratio.min(), part.ratio.max()], [i, i], lw=1.5, c=colors[model])
            for j, s in enumerate(SEEDS):
                row = part[part.seed == s].iloc[0]
                a.scatter(row.ratio, i + (j - 1) * 0.15, s=25, c=colors[model], marker=markers[s], edgecolors='white', lw=0.55, zorder=3)
        a.axvline(1, c='#687780', ls=(0, (3, 2)), lw=0.8)
        a.set_xlim(0.85, 1.025)
        a.set_ylim(1.6, -0.7)
        a.set_yticks([0, 1], MODELS, fontweight='bold')
        a.xaxis.set_major_locator(FixedLocator([0.85, 0.9, 0.95, 1]))
        a.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:.2f}'))
        a.set_xlabel('MSE / strong baseline (×)')
        a.grid(axis='x', c='#E4E8EA', lw=0.5)
        a.set_axisbelow(True)
        a.legend(handles=[Line2D([], [], ls='', marker=markers[s], ms=4, c='#65747D', label=str(s)) for s in SEEDS], loc='upper left', frameon=False, fontsize=6.3, handletextpad=0.3, borderpad=0.2)
        a.text(0.02, 0.025, '15 treated mice · 3 shared vehicle references', transform=a.transAxes, fontsize=6.4, color='#60727C')
        values = matched[MODELS].to_numpy()
        low = min(0.6, float(values.min()) * 0.9)
        high = max(1.3, float(values.max()) * 1.1)
        norm = LogNorm(vmin=0.1, vmax=30)
        points = b.scatter(matched[MODELS[0]], matched[MODELS[1]], c=matched.dose_mgkg, cmap='viridis', norm=norm, s=29, edgecolors='white', lw=0.55, zorder=3)
        b.plot([low, high], [low, high], c='#9AA8AF', lw=0.8, ls=(0, (2, 2)))
        b.axvline(1, c='#CCD4D8', lw=0.6)
        b.axhline(1, c='#CCD4D8', lw=0.6)
        b.set_xlim(low, high)
        b.set_ylim(low, high)
        b.set_xlabel('D-SPIN error ratio (×)')
        b.set_ylabel('scDiffusion error ratio (×)')
        b.text(0.03, 0.97, 'One point = one treated mouse', transform=b.transAxes, va='top', fontsize=6.4, color='#627780')
        cb = mp.fig.colorbar(points, cax=b.inset_axes([1.04, 0.04, 0.035, 0.91]))
        cb.set_ticks([0.1, 0.3, 1, 10, 30], labels=['0.1', '0.3', '1', '10', '30'])
        cb.ax.tick_params(labelsize=6, width=0.4, length=2)
        cb.ax.set_title('mg/kg', fontsize=6, pad=5)
        cb.outline.set_linewidth(0.45)
        doses = [0.1, 0.3, 1, 10, 30]
        for j, model in enumerate(MODELS):
            part = animal[animal.model == model]
            medians = []
            for i, dose in enumerate(doses):
                sub = part[part.dose_mgkg == dose].sort_values('mouse')
                assert len(sub) == 3
                x = i + (j - 0.5) * 0.18 + np.array([-0.035, 0, 0.035])
                c.scatter(x, sub.ratio, s=18, c=colors[model], alpha=0.7, edgecolors='white', lw=0.4, zorder=3)
                medians.append(sub.ratio.median())
            c.plot(np.arange(5) + (j - 0.5) * 0.18, medians, c=colors[model], lw=1.15, ls='-' if j == 0 else '--', marker='D', ms=3, label=model, zorder=4)
        c.axhline(1, c='#7B8C95', ls=(0, (3, 2)), lw=0.7)
        c.set_xticks(range(5), ['0.1', '0.3', '1', '10', '30'])
        c.set_xlabel('Observed TCDD dose (mg/kg)')
        c.set_ylabel('Mouse MSE / baseline (×)')
        c.legend(loc='upper right', fontsize=6.4, frameon=False, handlelength=1.2, handletextpad=0.4)
        c.grid(axis='y', c='#E5EAEC', lw=0.45)
        c.set_axisbelow(True)
        c.text(0, -0.29, 'Points: mice; diamonds: dose median\nSeeds summarized within each mouse', transform=c.transAxes, fontsize=5.9, color='#637780')
        for model in MODELS:
            part = seed[seed.model == model]
            for s in SEEDS:
                row = part[part.seed == s].iloc[0]
                d.scatter(row.median_fold_wall_s, row.ratio, s=30, c=colors[model], marker=markers[s], edgecolors='white', lw=0.5, zorder=3)
            row = part.median(numeric_only=True)
            d.annotate(model, (row.median_fold_wall_s, row.ratio), xytext=(0, 36), textcoords='offset points', ha='center', fontsize=7, fontweight='bold', color=colors[model])
        d.axhline(1, c='#7B8C95', ls=(0, (3, 2)), lw=0.7)
        d.set_xscale('log')
        d.set_xlim(50, 2300)
        d.set_ylim(0.85, 1.025)
        d.set_xlabel('Fit process wall time (s)')
        d.set_ylabel('MSE / strong baseline (×)')
        d.xaxis.set_major_locator(FixedLocator([60, 100, 300, 1000, 2000]))
        d.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{x:g}'))
        d.grid(c='#E5EAEC', lw=0.45)
        d.set_axisbelow(True)
        d.text(0.02, 0.97, 'D-SPIN: CPU8 · scDiffusion: Ascend910B4', transform=d.transAxes, va='top', fontsize=6.1, color='#637780')
        memory = fits.groupby('model').peak_host_gib.median()
        device = fits[fits.model == 'scDiffusion'].peak_device_mib.median()
        d.text(0, -0.29, f"Median host RSS: {memory['D-SPIN']:.2f} / {memory['scDiffusion']:.2f} GiB\nscDiffusion allocated NPU peak: {device:.1f} MiB", transform=d.transAxes, fontsize=6, color='#637780')
        mp.fig.canvas.draw()
        for suffix in ['pdf', 'svg', 'png']:
            cns.savefig(OUT / f'EV03_external_conditional_generation.{suffix}', fig=mp.fig, dpi=600, bbox_inches=None)
        plt.close(mp.fig)
    manifest = dict(figure='EV03', models=MODELS, native_fits=18, treated_test_mice=15, shared_vehicle_references=3, seeds=SEEDS, transformations='Cohort macro ratios, within-mouse medians over computational seeds, observed-dose medians over three mice, actual process-wall medians; no new model fitting, statistical tests or resampling', scope='One observed-condition generation task in an external original study; no unseen-intervention causal GRN validation. Folds share animal training/validation roles; seeds are computational repeats. Different native hardware, no hardware-normalized efficiency or Pareto claim.', plot_costs='Actual original process wall times including setup/training/validation/inference; host/device memory from saved fit receipts. No cost assigned to the baseline.', sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (OUT / 'EV03_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(figure='EV03', models=MODELS, native_fits=18, files=['PDF', 'SVG', 'PNG'])))
if __name__ == '__main__':
    main()