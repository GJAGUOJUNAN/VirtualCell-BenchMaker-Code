"""Rank trajectories on a fixed model set alongside every frozen reversal record."""

import json
import numpy as np
import pandas as pd
import cnsplots as cns
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from common import OUT, REPO, TASKS, TASK_COLORS, MODEL_COLORS, BOARDS, BOARD_LABELS
from common import SOURCE, SOURCE_FILES, load_gains, style_context, panel_title, label_panel, task_legend, export


MODELS = ["CMonge", "CPA", "CRISP", "CellOT", "PRnet", "chemCPA", "scPILOT", "scVIDR"]
DATASETS = ["D012", "D015", "D048", "D054"]


def main():
    frame = load_gains()
    selection = []
    for dataset, group in frame[frame.track == "B"].groupby("dataset"):
        sets = [set(group[group.board == b].model) for b in BOARDS]
        shared = set.intersection(*sets)
        selection.append(dict(dataset=dataset, scored_models_both_boards=len(shared),
                              displayed=dataset in DATASETS, shared_with_display_set=len(shared & set(MODELS)),
                              reason="Fixed 8-model cohort available on both boards" if dataset in DATASETS
                              else "Only 6 models scored; retained in full reversal atlas"))
    pd.DataFrame(selection).to_csv(SOURCE / "figure_4_dataset_selection.csv", index=False)
    ranks = frame[frame.model.isin(MODELS) & frame.dataset.isin(DATASETS)].copy()
    assert len(ranks) == 64
    assert set(ranks.units) == {1}
    ranks["rank"] = ranks.groupby(["board", "dataset"])["ratio"].rank(method="min")
    ranks["dataset_index"] = ranks.dataset.map({d: i for i, d in enumerate(DATASETS)})
    ranks[["board", "dataset", "model", "ratio", "rank"]].to_csv(SOURCE / "figure_4_display_ranks.csv", index=False)
    reversals = pd.read_csv(REPO / "output/reversals.csv")
    contrasts = sorted(set(zip(reversals.track, reversals.dataset_a, reversals.dataset_b)))
    count_rows = []
    for i, (track, first, second) in enumerate(contrasts):
        for board in BOARDS:
            count = len(reversals[(reversals.track == track) & (reversals.dataset_a == first)
                                  & (reversals.dataset_b == second) & (reversals.board == board)])
            count_rows.append(dict(contrast=f"{i:02d} {first} / {second}", board=BOARD_LABELS[board],
                                   track=track, task_index=list(TASKS).index(track), records=count))
    counts = pd.DataFrame(count_rows)
    assert counts.records.sum() == 84
    counts.to_csv(SOURCE / "figure_4_reversal_atlas.csv", index=False)
    with style_context():
        fig = cns.figure(180, 245, unit="mm")
        for i, board in enumerate(BOARDS):
            ax = fig.add_axes([0.09, 0.70 - i * 0.27, 0.47, 0.20])
            label_panel(ax, "ab"[i])
            panel_title(ax, f"Within-dataset model ranks · {BOARD_LABELS[board]}")
            for k in [0, 2]:
                ax.axvspan(k - 0.22, k + 0.22, color="#F3F5F7", zorder=0)
            ax.grid(axis="y", color="#E7EBEF", lw=0.45)
            for model in MODELS:
                data = ranks[(ranks.model == model) & (ranks.board == board)].sort_values("dataset_index")
                cns.lineplot(data=data, x="dataset_index", y="rank", estimator=None, errorbar=None,
                             ax=ax, color=MODEL_COLORS[model], lw=1.4, legend=False,
                             path_effects=[pe.Stroke(linewidth=2.5, foreground="white"), pe.Normal()])
                cns.scatterplot(data=data, x="dataset_index", y="rank", ax=ax, s=16,
                                color=MODEL_COLORS[model], linewidth=0.5, legend=False,
                                marker="o" if board == "best" else "^", zorder=4)
                ax.collections[-1].set_edgecolors("white")
                if board == "budget":
                    ax.collections[-1].set_facecolors("white")
                    ax.collections[-1].set_edgecolors(MODEL_COLORS[model])
                    ax.collections[-1].set_linewidth(0.65)
                last = data.iloc[-1]
                ax.text(3.12, last["rank"], model, color=MODEL_COLORS[model], fontsize=7,
                        va="center", clip_on=False, fontweight="bold")
            ax.set(xlim=(-0.15, 3.1), ylim=(8.6, 0.4), ylabel="Rank among the same 8 models", xlabel="")
            ax.set_xticks(range(4), DATASETS)
            ax.set_yticks(range(1, 9))
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(axis="x", length=0, pad=7)

        host = fig.add_axes([0.83, 0.43, 0.14, 0.48])
        label_panel(host, "c")
        panel_title(host, "Reversal records\nall tasks · 1 pp")
        cmap = ListedColormap(list(TASK_COLORS.values()))
        dot = cns.dotplot(counts, x="board", y="contrast", color="task_index", size="records", value="records",
                          ax=host, row_cluster=False, col_cluster=False, legend=False, cmap=cmap,
                          vmin=-0.5, vmax=3.5, min_s=0, max_s=140,
                          xticklabels_rotation=0, rasterized=False,
                          x_order=["12 h", "30 min"], y_order=[f"{i:02d} {a} / {b}" for i, (_, a, b) in enumerate(contrasts)],
                          xlabel="", ylabel="")
        dot.ax_heatmap.set_xlabel("")
        dot.ax_heatmap.set_ylabel("")
        dot.hm_ax.set_xlabel("")
        dot.hm_ax.set_ylabel("")
        for i, (track, first, second) in enumerate(contrasts):
            for j, board in enumerate(BOARDS):
                value = int(counts.loc[(counts.contrast == f"{i:02d} {first} / {second}")
                                       & (counts.board == BOARD_LABELS[board]), "records"].iloc[0])
                dot.hm_ax.text(j + 1.26, i + 1, str(value), ha="left", va="center",
                                    fontsize=7, color="#27333F")
        dot.hm_ax.set_yticks(np.arange(len(contrasts)) + 1,
                                 [f"{a} / {b}" for _, a, b in contrasts], fontsize=7)
        dot.hm_ax.set_xticklabels(["12 h", "30 min"], va="top")
        dot.hm_ax.tick_params(axis="x", pad=5)
        for tick, (track, _, _) in zip(dot.hm_ax.get_yticklabels(), contrasts):
            tick.set_color(TASK_COLORS[track])
        sizes = [Line2D([], [], marker="o", lw=0, color="#82939F", markersize=np.sqrt(n * 140 / 9), label=str(n))
                 for n in [1, 4, 9]]
        fig.legend(handles=sizes, title="Area = records", title_fontsize=7, fontsize=7, ncol=3,
                   bbox_to_anchor=(0.87, 0.365), loc="center", frameon=False, markerscale=1,
                   handlelength=1.5, handletextpad=0.5, columnspacing=0.6)
        fig.text(0.09, 0.365, "Four datasets retain the same 8 models on both boards.\nD007 has only 6 models; MAP is unavailable on D015.",
                 fontsize=6.7, color="#4D5B66")
        fig.text(0.09, 0.330, "Lines link categorical datasets, not time. Ranks use seed means; reversals retain all 3 × 3 seed pairs.",
                 fontsize=6.7, color="#4D5B66")
        task_legend(fig, anchor=(0.53, 0.005), loc="lower center")

        pairs=json.loads(SOURCE_FILES[-2].read_text(encoding="utf-8"))["within_dataset_pairwise"]
        case=[p for p in pairs if {p["model_a"],p["model_b"]}=={"CPA","scPILOT"} and p["dataset"] in DATASETS]
        assert len(case)==8
        ax=fig.add_axes([.11,.105,.47,.18])
        label_panel(ax,"d"); panel_title(ax,"A frozen model-pair contrast")
        ax.axvspan(-1,1,color="#E8EDF0",zorder=0)
        ledger=[]
        for row in case:
            sign=1 if row["model_a"]=="CPA" else -1
            low,high=sorted(sign*v for v in row["across_seed_gap_pp"])
            gap=sign*row["gap_pp"]
            y=DATASETS.index(row["dataset"])+(-.14 if row["board"]=="best" else .14)
            ax.hlines(y,low,high,color="#8D9BA6",lw=.8)
            ax.scatter(gap,y,s=20,marker="o" if row["board"]=="best" else "^",
                       facecolors="#637D8E" if row["board"]=="best" else "white",edgecolors="#637D8E",lw=.8,zorder=3)
            ledger.append(dict(dataset=row["dataset"],board=row["board"],gap_pp=gap,low_pp=low,high_pp=high))
        ax.axvline(0,color="#6A7E8B",lw=.7,ls="--")
        ax.set(yticks=range(4),yticklabels=DATASETS,ylim=(3.6,-.6),xlabel="MSE gain gap: CPA − scPILOT (pp)")
        ax.legend(handles=[Line2D([],[],marker=m,lw=0,color="#637D8E",markerfacecolor=fc,label=t,markersize=4)
                           for m,fc,t in [("o","#637D8E","12 h"),("^","white","30 min")]],
                  loc="upper right",fontsize=6.5,frameon=False,markerscale=1)
        pd.DataFrame(ledger).to_csv(SOURCE/"figure_4_pair_contrast.csv",index=False)
        ax=fig.add_axes([.75,.105,.22,.18])
        label_panel(ax,"e"); panel_title(ax,"Threshold sensitivity")
        summary=json.loads((REPO/"output/summary.json").read_text(encoding="utf-8"))
        values=[summary["threshold_sensitivity"][str(float(t))]["reversal"] for t in [0,1,5]]
        ax.bar(range(3),values,color=["#B2BEC6","#637D8E","#B2BEC6"],width=.55)
        for i,v in enumerate(values): ax.text(i,v+2,str(v),ha="center",fontsize=8,fontweight="bold")
        ax.set(xticks=range(3),xticklabels=["0","1","5"],ylim=(0,105),yticks=[0,50,100],
               xlabel="Minimum gap (pp)",ylabel="Reversal records")
        pd.DataFrame({"threshold_pp":[0,1,5],"reversals":values}).to_csv(SOURCE/"figure_4_thresholds.csv",index=False)
        fig.text(.11,.055,"d: intervals span all 9 cross-seed pairs; shaded band = ±1 pp. Reversal records reuse models and datasets.",fontsize=6.6,color="#4D5B66")
        export(fig,"figure_4_dataset_reversals")


if __name__ == "__main__":
    main()
