"""Figure 5. All five D065 models and the budget-dependent donor case."""
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from common import *


def main():
    donors=read_donors()
    names=[f"Donor {i:02d}" for i in range(1,13)]
    models=TASKS["C"][1]
    donors["values"]=donors.apply(lambda r:np.array([r[f"mse_seed_{s}"]/r.baseline_mse for s in SEEDS]),axis=1)
    donors["mean_ratio"]=donors["values"].map(np.mean)
    donors["all_improve"]=donors["values"].map(lambda v:max(v)<1)
    donors.drop(columns="values").to_csv(SOURCE/"figure_5_donors.csv",index=False)
    with style_context():
        fig=cns.figure(180,210,unit="mm")
        host=fig.add_axes([.22,.69,.75,.23])
        label_panel(host,"a"); panel_title(host,"All five models · the same 12 donors")
        index=[f"{m} · {BOARD_LABELS[b]}" for b in BOARDS for m in models]
        values=pd.DataFrame(index=index,columns=names,dtype=float)
        annotations=pd.DataFrame(index=index,columns=names,dtype=str)
        for b in BOARDS:
            for m in models:
                for donor in names:
                    r=donors[(donors.board==b)&(donors.model==m)&(donors.donor==donor)].iloc[0]
                    values.loc[f"{m} · {BOARD_LABELS[b]}",donor]=np.log2(r.mean_ratio)
                    annotations.loc[f"{m} · {BOARD_LABELS[b]}",donor]=f"{r.mean_ratio:.2g}"
        cmap=LinearSegmentedColormap.from_list("donor_error",["#4C859F","#F8F9FA","#B77D50"])
        norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=6)
        heat=cns.heatmapplot(values,ax=host,row_cluster=False,col_cluster=False,cmap=cmap,norm=norm,
                             annot=annotations,fmt="",annot_kws={"fontsize":6.6},linewidth=.6,linecolor="white",
                             show_rownames=True,show_colnames=True,xticklabels_rotation=45,
                             legend=False,rasterized=False,label="",xlabel="",ylabel="")
        inner=heat.heatmap_axes[0,0]
        inner.set_xticklabels([f"D{i:02d}" for i in range(1,13)],rotation=0)
        for tick,m in zip(inner.get_yticklabels(),models*2):
            tick.set_color(MODEL_COLORS[m]); tick.set_fontweight("bold")
        for i,(b,m) in enumerate((b,m) for b in BOARDS for m in models):
            for j,donor in enumerate(names):
                r=donors[(donors.board==b)&(donors.model==m)&(donors.donor==donor)].iloc[0]
                if r.all_improve:
                    inner.add_patch(Rectangle((j,i),1,1,fill=False,edgecolor="#255C62",lw=1))
        inner.axhline(5,color="white",lw=2)
        vector_colorbar(fig,[.74,.63,.23,.010],cmap,norm,[-1,0,3,6],"log2 relative MSE; cells show ratios")
        seed_markers=["o","s","^"]
        wins={}
        for j,b in enumerate(BOARDS):
            ax=fig.add_axes([.12+j*.45,.29,.32,.28])
            label_panel(ax,"bc"[j]); panel_title(ax,f"scChronos · {BOARD_LABELS[b]}")
            rows=donors[(donors.board==b)&(donors.model=="scChronos")].set_index("donor").loc[names]
            allvals=np.concatenate(rows["values"].to_list())
            wins[b]=np.sum(np.vstack(rows["values"])<1,axis=0)
            for i,r in enumerate(rows.itertuples()):
                if i%2==0: ax.axhspan(i-.48,i+.48,color="#F3F5F6",zorder=0)
                ax.hlines(i,min(r.values),max(r.values),color="#A5B1BA",lw=.65)
                for k,v in enumerate(r.values):
                    ax.scatter(v,i+(k-1)*.14,s=13,marker=seed_markers[k],color=MODEL_COLORS["scChronos"],zorder=3)
            ax.axvline(1,color="#71808A",ls="--",lw=.8)
            ax.set(xscale="log",xlim=(min(.7,allvals.min()/.98),max(1.25,allvals.max()*1.05)),
                   ylim=(11.6,-.6),xlabel="Donor MSE / strong baseline")
            ticks=[.75,.9,1,1.2] if b=="best" else [.75,1,2,4,8]
            ax.set_xticks(ticks,[str(x) for x in ticks]); ax.minorticks_off()
            ax.set_yticks(range(12),[f"D{i:02d}" for i in range(1,13)])
        fig.legend(handles=[Line2D([],[],marker=m,lw=0,color=MODEL_COLORS["scChronos"],label=str(s),markersize=4)
                            for m,s in zip(seed_markers,SEEDS)],ncol=3,loc="center",bbox_to_anchor=(.41,.635),
                   frameon=False,fontsize=6.7,markerscale=1,handletextpad=.4,columnspacing=.9)
        ax=fig.add_axes([.12,.085,.80,.10])
        label_panel(ax,"d"); panel_title(ax,"Donors improved per computational seed")
        for j,b in enumerate(BOARDS):
            x=np.arange(3)+(j-.5)*.30
            ax.bar(x,wins[b],width=.28,color="#7589A8" if b=="best" else "white",
                   edgecolor="#7589A8",hatch=None if b=="best" else "///",lw=.7,label=BOARD_LABELS[b])
            for xpos,n in zip(x,wins[b]): ax.text(xpos,n+.35,str(n),ha="center",fontsize=7,fontweight="bold")
        ax.set(xticks=np.arange(3),xticklabels=[str(s) for s in SEEDS],ylim=(0,13.7),ylabel="Donors",yticks=[0,6,12])
        ax.legend(loc="upper right",bbox_to_anchor=(1,1.30),frameon=False,fontsize=7,ncol=2,borderaxespad=0)
        fig.text(.12,.023,"D065 · one held-out stage. Donors are biological test units; seeds are computational repeats.",fontsize=6.7,color="#53646F")
        export(fig,"figure_5_donor_consistency")

if __name__=="__main__":
    main()
