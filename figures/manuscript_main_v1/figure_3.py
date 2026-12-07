"""Figure 3. Budget comparisons and all seed results in the prespecified stable subset."""
from matplotlib.lines import Line2D
from common import *


def main():
    frame = load_gains()
    paired = frame[frame.board=="best"].merge(frame[frame.board=="budget"],
                on=["track","dataset","model"],suffixes=("_best","_budget"))
    assert len(paired)==90
    stable = frame[frame.all_improve][["track","model","dataset"]].drop_duplicates()
    stable["order"] = stable.model.map({m:i for i,m in enumerate(MODELS)})
    stable = stable.sort_values(["order","dataset"])
    assert len(stable)==14
    paired[["track","dataset","model","ratio_best","ratio_budget"]].to_csv(SOURCE/"figure_3_budget_pairs.csv",index=False)
    selected = frame.merge(stable[["model","dataset"]],on=["model","dataset"])
    selected.drop(columns=["gains","ratios","original_gains"]).to_csv(SOURCE/"figure_3_stable_subset.csv",index=False)
    with style_context():
        fig=cns.figure(180,200,unit="mm")
        task_legend(fig)
        ax=fig.add_axes([.11,.61,.36,.29])
        label_panel(ax,"a"); panel_title(ax,"Same model–dataset · two budgets")
        for row in paired.itertuples():
            ax.plot([min(row.ratios_budget),max(row.ratios_budget)],[row.ratio_best]*2,color="#D0D6DB",lw=.45,zorder=0)
            ax.plot([row.ratio_budget]*2,[min(row.ratios_best),max(row.ratios_best)],color="#D0D6DB",lw=.45,zorder=0)
        for task in TASKS:
            sub=paired[paired.track==task]
            cns.scatterplot(sub,x="ratio_budget",y="ratio_best",s=16,color=TASK_COLORS[task],ax=ax,legend=False,zorder=3)
        hi=max(max(v) for v in list(paired.ratios_budget)+list(paired.ratios_best))*1.3
        ax.plot([.4,hi],[.4,hi],ls="--",color="#667B88",lw=.7)
        ax.axvline(1,color="#B2BBC1",lw=.6); ax.axhline(1,color="#B2BBC1",lw=.6)
        ax.set(xscale="log",yscale="log",xlim=(.4,hi),ylim=(.4,hi),
               xlabel="30 min · relative MSE",ylabel="12 h · relative MSE")
        ax.minorticks_off()
        ax.text(.04,.94,"90 shared conditions",transform=ax.transAxes,fontsize=7,va="top")
        ax=fig.add_axes([.61,.61,.35,.29])
        label_panel(ax,"b"); panel_title(ax,"Computational-seed agreement")
        records=[]
        colors=["#658F88","#D2BC89","#AE8C99"]
        for i,board in enumerate(BOARDS):
            rows=frame[frame.board==board]
            allbad=rows.gains.map(lambda v: max(v)<0)
            counts=[int(rows.all_improve.sum()),int((~rows.all_improve & ~allbad).sum()),int(allbad.sum())]
            start=0
            for category,n,color in zip(["All improve","Mixed / zero","All worse"],counts,colors):
                ax.barh(i,n,left=start,height=.42,color=color,edgecolor="white",lw=.8)
                ax.text(start+n/2,i,str(n),ha="center",va="center",fontsize=8,fontweight="bold",color="white" if category!="Mixed / zero" else "#35454E")
                records.append(dict(board=board,category=category,count=n,scored=len(rows)))
                start+=n
        ax.set(yticks=[0,1],yticklabels=["12 h · n=90","30 min · n=92"],xlabel="Model–dataset conditions",xlim=(0,96))
        ax.invert_yaxis(); ax.set_xticks([0,30,60,90])
        ax.legend(handles=[Line2D([],[],marker="s",lw=0,color=c,label=t) for c,t in
                           zip(colors,["All improve","Mixed / zero","All worse"])],
                  fontsize=6.5,loc="center",bbox_to_anchor=(.5,.5),ncol=1,frameon=False,markerscale=1)
        pd.DataFrame(records).to_csv(SOURCE/"figure_3_seed_classes.csv",index=False)
        ax=fig.add_axes([.25,.12,.70,.35])
        label_panel(ax,"c"); panel_title(ax,"Stable in either board · all seeds in 14 conditions")
        for i,row in enumerate(stable.itertuples()):
            for board in BOARDS:
                sub=frame[(frame.model==row.model)&(frame.dataset==row.dataset)&(frame.board==board)]
                if sub.empty: continue
                values=sub.iloc[0].ratios
                y=i+(-.16 if board=="best" else .16)
                ax.hlines(y,min(values),max(values),color=MODEL_COLORS[row.model],lw=.8,alpha=.6)
                ax.scatter(values,[y]*3,s=15,marker="o" if board=="best" else "^",
                           facecolors=MODEL_COLORS[row.model] if board=="best" else "white",
                           edgecolors=MODEL_COLORS[row.model],lw=.65,zorder=3)
        ax.axvline(1,color="#677983",ls="--",lw=.8)
        vals=np.concatenate(selected.ratios.to_list())
        ax.set(xscale="log",xlim=(vals.min()/1.2,vals.max()*1.2),ylim=(13.6,-.6),xlabel="MSE / strong baseline")
        ax.set_yticks(range(14),[f"{r.model} · {r.dataset}" for r in stable.itertuples()])
        for tick,r in zip(ax.get_yticklabels(),stable.itertuples()):
            tick.set_color(MODEL_COLORS[r.model]); tick.set_fontweight("bold")
        ax.minorticks_off()
        ticks=[v for v in [.5,1,2,4,8] if ax.get_xlim()[0]<=v<=ax.get_xlim()[1]]
        ax.set_xticks(ticks,[str(v) for v in ticks])
        board_legend(fig,anchor=(.81,.51))
        fig.text(.25,.025,"Subset rule: all three seeds improve in at least one board. Complete results remain in Fig. 2.",fontsize=6.7,color="#50606D")
        export(fig,"figure_3_budget_seed_stability")

if __name__=="__main__":
    main()
