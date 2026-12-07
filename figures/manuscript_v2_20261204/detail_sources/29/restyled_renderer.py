"""Measured time, memory and Pareto comparison on the exact external panel."""
import argparse, json
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np, pandas as pd, cnsplots as cns
from common_plot import ROOT, OUT, MODELS, COLORS, style, load, tidy, model_ticks, save

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--allow-partial', action='store_true')
    args = ap.parse_args()
    fits, animal, target, cost, panel = load(args.allow_partial)
    joined = fits[['model', 'seed', 'ratio']].merge(cost, on=['model', 'seed'], validate='one_to_one')
    baseline = json.loads((ROOT / 'sources/atlas_baselines_ready.json').read_text(encoding='utf-8'))
    basewall = baseline['wall_seconds']
    baserss = baseline['peak_rss_kib'] / 1024 ** 2
    rows = []
    for model in MODELS:
        part = joined[joined.model == model]
        if part.empty:
            continue
        assert part.launch_to_exit_wall_seconds.notna().all()
        rows.append(dict(model=model, wall_s=part.launch_to_exit_wall_seconds.median(), ratio=part.ratio.median(), backend=part.backend.iloc[0], host_gib=part.peak_rss_kib.median() / 1024 ** 2, device_gib=part.peak_npu_allocated_bytes.median() / 1024 ** 3 if part.backend.iloc[0] == 'npu' else np.nan, seeds=len(part)))
    summary = pd.DataFrame(rows)
    frontier = summary[['model', 'wall_s', 'ratio']].to_dict('records') + [dict(model='Strong baseline portfolio', wall_s=basewall, ratio=1.0)]
    for row in frontier:
        row['nondominated'] = not any((other['wall_s'] <= row['wall_s'] and other['ratio'] <= row['ratio'] and (other['wall_s'] < row['wall_s'] or other['ratio'] < row['ratio']) for other in frontier))
    source = OUT / 'source_data'
    source.mkdir(exist_ok=True)
    joined.to_csv(source / 'EVG02_measured_seed_resources.csv', index=False)
    summary.to_csv(source / 'EVG02_model_medians.csv', index=False)
    pd.DataFrame(frontier).to_csv(source / 'EVG02_observed_pareto.csv', index=False)
    with style():
        mp = cns.multipanel(max_width=510, title='Measured prediction quality and computational cost')
        a = mp.panel('A', width=410, height=150, pad_left=8, pad_top=14, margin_left=10, margin_right=12, margin_top=10, margin_bottom=42)
        b = mp.panel('B', width=180, height=115, pad_left=8, pad_top=14, margin_left=10, margin_right=18, margin_top=8, margin_bottom=62)
        c = mp.panel('C', width=150, height=115, pad_left=8, pad_top=14, margin_left=0, margin_right=10, margin_top=8, margin_bottom=62)
        for ax, title in [(a, 'Observed accuracy and job wall time'), (b, 'Native timing components'), (c, 'Measured peak memory')]:
            tidy(ax, title)
        a.set_xscale('log')
        a.set_yscale('log')
        a.axhline(1, color='#85969D', lw=0.7, ls=(0, (3, 2)))
        for model, dx, dy in [('GEARS', -10, 28), ('GPerturb', 4, -16), ('PerturbNet', -44, 10), ('Squidiff', -48, 8), ('State', 5, 8), ('scDFM', -28, -17)]:
            part = joined[joined.model == model]
            if part.empty:
                continue
            row = summary[summary.model == model].iloc[0]
            color = COLORS[model]
            cpu = row.backend == 'cpu'
            a.scatter(part.launch_to_exit_wall_seconds, part.ratio, s=12, facecolor='none' if cpu else color, edgecolor=color, lw=0.6, alpha=0.3, zorder=2)
            a.plot([part.launch_to_exit_wall_seconds.min(), part.launch_to_exit_wall_seconds.max()], [row.ratio] * 2, color=color, lw=0.65, zorder=2)
            a.plot([row.wall_s] * 2, [part.ratio.min(), part.ratio.max()], color=color, lw=0.65, zorder=2)
            a.scatter(row.wall_s, row.ratio, s=38, facecolor='white' if cpu else color, edgecolor=color, lw=1.1, zorder=4)
            a.annotate(model, (row.wall_s, row.ratio), xytext=(dx, dy), textcoords='offset points', fontsize=7, fontweight='bold', color=color, arrowprops=dict(arrowstyle='-', lw=0.45, color=color), annotation_clip=False)
        a.scatter(basewall, 1, s=80, color='#334B57', marker='*', zorder=5)
        a.annotate('Strong baseline\n4-candidate portfolio', (basewall, 1), xytext=(7, 9), textcoords='offset points', fontsize=7, fontweight='bold', color='#334B57')
        front = sorted([r for r in frontier if r['nondominated']], key=lambda r: r['wall_s'])
        if len(front) > 1:
            a.step([r['wall_s'] for r in front], [r['ratio'] for r in front], where='post', lw=0.8, ls=(0, (3, 2)), color='#4F6772', zorder=1)
        for row in front:
            a.scatter(row['wall_s'], row['ratio'], s=118, facecolor='none', edgecolor='#536E79', lw=0.6, zorder=1)
        low = min(basewall, summary.wall_s.min()) * 0.55
        high = summary.wall_s.max() * 1.75
        a.set_xlim(low, high)
        a.set_ylim(min(0.75, summary.ratio.min() * 0.8), max(1.8, summary.ratio.max() * 1.5))
        a.set_xlabel('Launch-to-exit wall time (s; log scale)')
        a.set_ylabel('MSE / strong baseline (×)')
        xt = [v for v in [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000] if low < v < high]
        a.set_xticks(xt, [f'{v:g}' for v in xt])
        a.minorticks_off()
        yt = [v for v in [0.5, 1, 2, 4, 10, 20, 40, 100] if a.get_ylim()[0] <= v <= a.get_ylim()[1]]
        a.set_yticks(yt, [f'{v:g}' for v in yt])
        a.grid(color='#E4E9EB', lw=0.45)
        a.set_axisbelow(True)
        a.legend(handles=[Line2D([], [], ls='', marker='o', ms=4.5, mfc='white', mec='#526D79', label='CPU'), Line2D([], [], ls='', marker='o', ms=4.5, color='#526D79', label='CPU + NPU'), Line2D([], [], ls='', marker='o', ms=7, mfc='none', mec='#526D79', mew=0.6, label='Observed nondominated')], loc='upper left', frameon=False, fontsize=6.4)
        fields = [('training_seconds', 'o', 'Train', -0.18), ('validation_seconds', 's', 'Validate', 0), ('inference_seconds', '^', 'Infer', 0.18)]
        valid = []
        for i, model in enumerate(MODELS):
            part = joined[joined.model == model]
            for field, marker, label, offset in fields:
                values = part[field].dropna()
                if values.empty:
                    continue
                assert values.gt(0).all()
                valid.extend(values)
                b.plot([values.min(), values.max()], [i + offset] * 2, color=COLORS[model], lw=0.7)
                b.scatter(values.median(), i + offset, s=18, color=COLORS[model], marker=marker, zorder=3)
        b.set_xscale('log')
        b.set_xlim(min(valid) * 0.45, max(valid) * 1.8)
        b.set_ylim(5.65, -0.65)
        model_ticks(b)
        b.set_xlabel('Native component time (s)')
        ticks = [v for v in [0.01, 0.1, 1, 10, 100, 1000, 10000] if b.get_xlim()[0] <= v <= b.get_xlim()[1]]
        b.set_xticks(ticks, [f'{v:g}' for v in ticks])
        b.minorticks_off()
        b.grid(axis='x', color='#E4E9EB', lw=0.45)
        b.set_axisbelow(True)
        b.legend(handles=[Line2D([], [], ls='', marker=m, ms=3.5, color='#637782', label=l) for f, m, l, o in fields], ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.28), frameon=False, fontsize=6.4, handletextpad=0.3, columnspacing=0.8)
        c.set(xlim=(0, 2), ylim=(7, 0))
        c.set_xticks([0.5, 1.5], ['Parent RSS', 'NPU tensors'], fontweight='bold', fontsize=7)
        c.xaxis.tick_top()
        c.tick_params(length=0)
        c.set_yticks(np.arange(7) + 0.5, MODELS + ['Baseline'], fontweight='bold', fontsize=7.2)
        c.spines[:].set_visible(False)
        maximum = max(summary.host_gib.max(), summary.device_gib.max(), baserss)
        for i, model in enumerate(MODELS + ['Baseline']):
            data = summary[summary.model == model] if model != 'Baseline' else None
            color = COLORS.get(model, '#617984')
            values = [baserss, np.nan] if model == 'Baseline' else [np.nan, np.nan] if data.empty else [data.iloc[0].host_gib, data.iloc[0].device_gib]
            for j, value in enumerate(values):
                c.add_patch(Rectangle((j, i), 1, 1, facecolor='#F1F4F5', edgecolor='white', lw=1))
                if np.isfinite(value):
                    c.add_patch(Rectangle((j + 0.05, i + 0.72), 0.9 * value / maximum, 0.07, facecolor=color, edgecolor='none'))
                    c.text(j + 0.5, i + 0.42, f'{value:.2f}', ha='center', va='center', fontsize=7.5, color='#233D49')
                else:
                    c.text(j + 0.5, i + 0.42, '—', ha='center', va='center', fontsize=7.5, color='#9AA7AD')
        for label, model in zip(c.get_yticklabels(), MODELS + ['Baseline']):
            label.set_color(COLORS.get(model, '#617984'))
        c.set_xlabel('Median peak memory (GiB)', labelpad=10)
        c.text(0.5, -0.27, 'CPU device memory: not applicable', transform=c.transAxes, ha='center', fontsize=6.3, color='#617580')
        if not args.allow_partial:
            mp.fig.text(0.5, 0.012, 'Native clocks differ; actual elapsed costs are shown. Model-specific representations are disclosed.', ha='center', fontsize=6.5, color='#536A74')
        save(mp.fig, 'EVG02_measured_computational_efficiency', [ROOT / 'results/fit_scores.csv', ROOT / 'results/resource_costs.csv', ROOT / 'sources/atlas_baselines_ready.json', ROOT / 'protocol/budget_accounting.json'], args.allow_partial)
if __name__ == '__main__':
    main()