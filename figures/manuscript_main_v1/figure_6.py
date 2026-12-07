"""Figure 6. Full genetic context and the matched-condition GPerturb example."""
from matplotlib.lines import Line2D
from common import *


def main():
    data=pd.read_csv(REPO/"output/genetic_summary.csv")
    data["relative_mse"]=data.model_mse/data.baseline_mse
    data["mse_gain_pct"]=100*(1-data.relative_mse)
    data.to_csv(SOURCE/"figure_6_direction_records.csv",index=False)
    selected=data[(data.dataset=="D045")&(data.model=="GPerturb")]
    assert set(selected.conditions)=={672}
    with style_context():
        fig=cns.figure(180,190,unit="mm")
        board_legend(fig)
        for i,dataset in enumerate(["D029","D036","D045"]):
            ax=fig.add_axes([.11+(i%2)*.50,.60-(i//2)*.44,.35,.29])
            label_panel(ax,"abc"[i]); panel_title(ax,f"{dataset} · top 5% observed shifts")
            sub=data[(data.dataset==dataset)&(data.fraction==.05)]
            for (m,b),group in sub.groupby(["model","board"]):
                ax.scatter(group.relative_mse,group.direction_gap_pp,s=20,marker="o" if b=="best" else "^",
                           facecolors=MODEL_COLORS[m] if b=="best" else "white",edgecolors=MODEL_COLORS[m],lw=.7,zorder=3)
            ax.axvline(1,color="#8B98A1",ls="--",lw=.7); ax.axhline(0,color="#8B98A1",ls=":",lw=.7)
            ax.set(xscale="log",xlim=(.7,160),ylim=(-28,75),
                   xlabel="MSE / strong baseline",ylabel="Direction accuracy gap (pp)")
            ax.set_xticks([1,10,100],["1","10","100"]); ax.minorticks_off()
            ax.set_yticks([-20,0,20,40,60])
            if dataset=="D045":
                ax.annotate("GPerturb",xy=(selected.relative_mse.iloc[0],selected.direction_gap_pp.iloc[0]),
                            xytext=(2,-18),fontsize=7,fontweight="bold",color=MODEL_COLORS["GPerturb"],
                            arrowprops=dict(arrowstyle="-",color="#8F9EA7",lw=.6))
        ax=fig.add_axes([.61,.16,.35,.29])
        label_panel(ax,"d"); panel_title(ax,"D045 · GPerturb · 672 conditions")
        for (b,seed),group in selected.groupby(["board","seed"]):
            group=group.sort_values("fraction")
            x=group.mse_gain_pct.iloc[0]
            ax.plot(group.mse_gain_pct,group.direction_gap_pp,color=MODEL_COLORS["GPerturb"],lw=.65,alpha=.7,zorder=1)
            for row in group.itertuples():
                ax.scatter(row.mse_gain_pct,row.direction_gap_pp,s=23,marker="o" if b=="best" else "^",
                           facecolors=MODEL_COLORS["GPerturb"] if row.fraction==.05 else "white",
                           edgecolors=MODEL_COLORS["GPerturb"],lw=.8,zorder=3)
            positions={("best",11017):(2.17,-.21,"right"),("budget",11017):(2.17,-.84,"right"),
                       ("best",22039):(1.16,-1.43,"left"),("budget",22039):(1.35,-1.14,"left"),
                       ("best",33071):(1.35,-.27,"left"),("budget",33071):(1.79,-1.24,"left")}
            tx,ty,ha=positions[b,seed]
            ax.annotate(f"{BOARD_LABELS[b]} · {seed}",xy=(x,group.direction_gap_pp.mean()),
                        xytext=(tx,ty),ha=ha,fontsize=6.2,color="#4D6A62",
                        arrowprops=dict(arrowstyle="-",lw=.45,color="#99A9A1"))
        ax.axhline(0,color="#8998A1",ls=":",lw=.7)
        ax.set(xlim=(1.12,2.20),ylim=(-1.55,.15),xlabel="MSE improvement (%)",ylabel="Direction accuracy gap (pp)")
        ax.text(.02,.97,"Filled: top 5% · open: top 10%",transform=ax.transAxes,va="top",fontsize=6.4)
        ax.set_xticks([1.2,1.5,1.8,2.1]); ax.set_yticks([-1.5,-1,-.5,0])
        fig.legend(handles=[Line2D([],[],marker="o",lw=0,color=MODEL_COLORS[m],label=m,markersize=4)
                            for m in TASKS["A"][1]],ncol=6,loc="lower center",bbox_to_anchor=(.52,.015),
                   frameon=False,fontsize=7,markerscale=1,columnspacing=.8,handletextpad=.4)
        fig.text(.11,.075,"Observed-shift direction scores. The GPerturb inset uses its own matched-condition MSE.",fontsize=6.7,color="#53646F")
        export(fig,"figure_6_expression_direction")

if __name__=="__main__":
    main()
