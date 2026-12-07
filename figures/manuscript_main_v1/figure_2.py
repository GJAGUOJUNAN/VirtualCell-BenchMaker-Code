"""Figure 2. Full error ranges, aligned advantages and baseline-strength comparison."""

import numpy as np
import pandas as pd
import cnsplots as cns
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.colorbar import ColorbarBase
from matplotlib.lines import Line2D
from common import OUT, MODELS, MODEL_COLORS, TASKS, TASK_COLORS, BOARDS, BOARD_LABELS
from common import SOURCE, vector_colorbar, load_gains, style_context, panel_title, label_panel, task_legend, export


def main():
    frame = load_gains()
    cmap = LinearSegmentedColormap.from_list("advantage", ["#F5F7F8", "#9AB8C5", "#386A85"])
    with style_context():
        fig = cns.figure(180, 200, unit="mm")
        task_legend(fig)
        zoom = fig.add_axes([0.18, 0.35, 0.30, 0.55])
        full = fig.add_axes([0.53, 0.35, 0.18, 0.55], sharey=zoom)
        for axis, label, title in [(zoom, "a", "Near-baseline detail"), (full, "b", "Full error range")]:
            label_panel(axis, label)
            panel_title(axis, title)
            axis.axvline(1, color="#657275", ls="--", lw=0.7, zorder=2)
            axis.set(xscale="log", ylim=(23.5, -0.5), xlabel="Relative MSE")
            axis.minorticks_off()
            for edge in (5.5, 14.5, 19.5):
                axis.axhline(edge, color="#D6DADF", lw=0.65, zorder=0)
        zoom.axvspan(0.45, 1, color="#F0F6F4", zorder=0)
        full.axvspan(0.45, 4, color="#F0F3F6", zorder=0)
        for i, model in enumerate(MODELS):
            rows = frame[frame.model == model]
            datasets = sorted(rows.dataset.unique())
            offsets = dict(zip(datasets, np.linspace(-0.08, 0.08, len(datasets))))
            for row in rows.itertuples():
                y = i + (-0.17 if row.board == "best" else 0.17) + offsets[row.dataset]
                for axis in (zoom, full):
                    low, high = min(row.ratios), max(row.ratios)
                    axis.hlines(y, low, high, color=MODEL_COLORS[model], alpha=0.42, lw=0.6, zorder=1)
                    axis.vlines([low, high], y - 0.025, y + 0.025, color=MODEL_COLORS[model], alpha=0.55, lw=0.6)
                    axis.scatter(row.ratio, y, s=12 if row.board == "best" else 15,
                                 marker="o" if row.board == "best" else "^",
                                 facecolors=MODEL_COLORS[model] if row.board == "best" else "white",
                                 edgecolors=MODEL_COLORS[model], linewidths=0.65, zorder=3)
            track = rows.iloc[0].track
            zoom.plot([-0.36] * 2, [i - 0.48, i + 0.48], transform=zoom.get_yaxis_transform(),
                      color=TASK_COLORS[track], lw=2, clip_on=False)
        zoom.set(xlim=(0.45, 4))
        zoom.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
        zoom.set_yticks(range(24), MODELS)
        for tick, model in zip(zoom.get_yticklabels(), MODELS):
            tick.set_color(MODEL_COLORS[model])
            tick.set_fontweight("bold")
        full.set_xlim(0.45, 5e5)
        full.set_xticks([1, 100, 10000], ["1", "$10^2$", "$10^4$"])
        full.tick_params(axis="y", labelleft=False, length=0)
        full.spines["left"].set_visible(False)
        full.legend(handles=[Line2D([], [], marker="o", lw=0, color="#556677", label="12 h", markersize=3.5),
                             Line2D([], [], marker="^", lw=0, color="#556677", markerfacecolor="white", label="30 min", markersize=4)],
                    loc="upper right", fontsize=6.5, frameon=False, markerscale=1, handletextpad=0.3)
        host = fig.add_axes([0.76, 0.35, 0.215, 0.55])
        label_panel(host, "c")
        panel_title(host, "Stable advantages")
        columns = ["Orig.\n12 h", "Strong\n12 h", "Orig.\n30 min", "Strong\n30 min"]
        values = pd.DataFrame(index=MODELS, columns=columns, dtype=float)
        annotations = pd.DataFrame(index=MODELS, columns=columns, dtype=str)
        ledger = []
        for model in MODELS:
            for j, (board, metric) in enumerate([(b, m) for b in BOARDS for m in ["original_all_improve", "all_improve"]]):
                rows = frame[(frame.model == model) & (frame.board == board)]
                count, n = int(rows[metric].sum()), len(rows)
                values.loc[model, columns[j]] = count / n
                annotations.loc[model, columns[j]] = f"{count}/{n}"
                ledger.append(dict(model=model, board=board, baseline="original" if j % 2 == 0 else "strong", wins=count, scored_datasets=n))
        heat = cns.heatmapplot(values, ax=host, row_cluster=False, col_cluster=False, label="", xlabel="", ylabel="",
                               cmap=cmap, legend=False, rasterized=False, show_rownames=False, show_colnames=True,
                               annot=annotations, fmt="", annot_kws={"fontsize": 7.2}, vmin=0, vmax=1,
                               linewidth=0.6, linecolor="white", xticklabels_rotation=0)
        inner = heat.heatmap_axes[-1, 0]
        inner.set_xticklabels(columns, rotation=0, ha="center", va="top", fontweight="bold")
        inner.tick_params(axis="x", pad=5)
        for edge in (6, 15, 20):
            heat.ax_heatmap.axhline(edge, color="white", lw=2)
        heat.ax_heatmap.axvline(2, color="white", lw=2)
        pd.DataFrame(ledger).to_csv(SOURCE / "figure_2_model_advantages.csv", index=False)


        ax = fig.add_axes([.20,.105,.46,.14])
        label_panel(ax,"d"); panel_title(ax,"All-seed advantages depend on the baseline")
        totals=[]
        for i,board in enumerate(BOARDS):
            rows=frame[frame.board==board]
            for j,(metric,color) in enumerate([("original_all_improve","#B5C7CD"),("all_improve","#386A85")]):
                count=int(rows[metric].sum())
                x=i+(j-.5)*.31
                ax.bar(x,count,width=.28,color=color,edgecolor="white",lw=.6)
                ax.text(x,count+.8,f"{count}/{len(rows)}",ha="center",fontsize=7.5,fontweight="bold")
                totals.append(dict(board=board,baseline="original" if j==0 else "strong",count=count,scored=len(rows)))
        ax.set(xticks=[0,1],xticklabels=["12 h","30 min"],ylim=(0,34),yticks=[0,10,20,30],ylabel="Conditions")
        ax.legend(handles=[Line2D([],[],marker="s",lw=0,color=c,label=t) for c,t in
                           [("#B5C7CD","Original"),("#386A85","Strong")]],fontsize=7,ncol=2,
                  loc="upper center",bbox_to_anchor=(.5,-.17),frameon=False,markerscale=1)
        vector_colorbar(fig,[.76,.13,.21,.014],cmap,Normalize(0,1),[0,.5,1],"Improved / scored datasets")
        pd.DataFrame(totals).to_csv(SOURCE/"figure_2_baseline_totals.csv",index=False)
        fig.text(.18,.025,"Points: seed means. Capped lines: seed ranges. Panel a expands the shaded range in b.",fontsize=6.7,color="#56636F")
        fig.text(.18,.010,"Relative MSE = model / strong baseline. Native and conditional NA entries have no scores.",fontsize=6.7,color="#56636F")
        export(fig,"figure_2_strong_baselines")

if __name__=="__main__":
    main()
