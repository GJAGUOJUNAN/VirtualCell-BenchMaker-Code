"""Complete frozen performance, top-10% direction and recorded-memory context."""
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
from matplotlib.patches import Rectangle
from common import *


def full_performance():
    frame=load_gains()
    cmap=LinearSegmentedColormap.from_list("full_error",["#4C859F","#FAFBFC","#BB8258"])
    norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=18)
    rowspec=[(.76,.16),(.49,.19),(.26,.145),(.075,.12)]
    ledger=[]
    with style_context():
        fig=cns.figure(180,245,unit="mm")
        for i,(task,(name,models)) in enumerate(TASKS.items()):
            datasets=sorted(frame.loc[frame.track==task,"dataset"].unique())
            for j,board in enumerate(BOARDS):
                y,h=rowspec[i]
                ax=fig.add_axes([.17+j*.47,y,.32,h])
                label_panel(ax,"abcdefgh"[2*i+j]); panel_title(ax,f"{name} · {BOARD_LABELS[board]}")
                values=pd.DataFrame(index=models,columns=datasets,dtype=float)
                annotations=pd.DataFrame(index=models,columns=datasets,dtype=str)
                for m in models:
                    for d in datasets:
                        group=frame[(frame.model==m)&(frame.dataset==d)&(frame.board==board)]
                        status="scored" if len(group) else "conditional NA" if d=="D045" else "native NA"
                        ratio=group.iloc[0].ratio if len(group) else np.nan
                        values.loc[m,d]=np.log2(ratio) if len(group) else np.nan
                        annotations.loc[m,d]=f"{ratio:.2g}" if len(group) else ""
                        ledger.append(dict(track=task,board=board,model=m,dataset=d,status=status,relative_mse=ratio))
                heat=cns.heatmapplot(values,ax=ax,row_cluster=False,col_cluster=False,cmap=cmap,norm=norm,
                                     annot=annotations,fmt="",annot_kws={"fontsize":6.8},show_rownames=True,
                                     show_colnames=True,legend=False,rasterized=False,linewidth=.65,linecolor="white",
                                     xticklabels_rotation=0,label="",xlabel="",ylabel="")
                inner=heat.heatmap_axes[0,0]
                inner.set_xticklabels(datasets,rotation=0,va="top")
                inner.tick_params(axis="x",pad=3)
                for mi,m in enumerate(models):
                    for di,d in enumerate(datasets):
                        group=frame[(frame.model==m)&(frame.dataset==d)&(frame.board==board)]
                        if group.empty:
                            inner.text(di+.5,mi+.5,"cNA" if d=="D045" else "NA",ha="center",va="center",fontsize=7,color="#68757E")
                        elif group.iloc[0].all_improve:
                            inner.add_patch(Rectangle((di,mi),1,1,fill=False,ec="#2F626D",lw=1))
                for tick,m in zip(inner.get_yticklabels(),models):
                    tick.set_color(MODEL_COLORS[m]); tick.set_fontweight("bold")
        vector_colorbar(fig,[.73,.019,.23,.01],cmap,norm,[-1,0,6,12,18],"log2 relative MSE")
        fig.text(.17,.017,"NA: native. cNA: fair-condition NA. Outline: all seeds improve.",fontsize=6.3,color="#53646F")
        pd.DataFrame(ledger).to_csv(SOURCE/"figure_S1_all_model_conditions.csv",index=False)
        export(fig,"supplementary/figure_S1_full_performance")


def top10_direction():
    data=pd.read_csv(REPO/"output/genetic_summary.csv")
    data["relative_mse"]=data.model_mse/data.baseline_mse
    data=data[data.fraction==.1]
    assert len(data)==102
    with style_context():
        fig=cns.figure(180,100,unit="mm")
        board_legend(fig)
        for i,dataset in enumerate(["D029","D036","D045"]):
            ax=fig.add_axes([.10+i*.31,.26,.25,.58])
            label_panel(ax,"abc"[i]); panel_title(ax,f"{dataset} · top 10%")
            sub=data[data.dataset==dataset]
            for (m,b),group in sub.groupby(["model","board"]):
                ax.scatter(group.relative_mse,group.direction_gap_pp,s=17,marker="o" if b=="best" else "^",
                           facecolors=MODEL_COLORS[m] if b=="best" else "white",edgecolors=MODEL_COLORS[m],lw=.65)
            ax.axhline(0,color="#8998A1",ls=":",lw=.7); ax.axvline(1,color="#8998A1",ls="--",lw=.7)
            ax.set(xscale="log",xlim=(.7,160),ylim=(-28,75),xlabel="Relative MSE",yticks=[-20,0,20,40,60])
            ax.set_xticks([1,10,100],["1","10","100"]); ax.minorticks_off()
            ax.set_ylabel("Direction gap (pp)" if i==0 else "")
        fig.legend(handles=[plt.Line2D([],[],marker="o",lw=0,color=MODEL_COLORS[m],label=m,markersize=4)
                            for m in TASKS["A"][1]],ncol=6,loc="lower center",bbox_to_anchor=(.52,.02),
                   frameon=False,fontsize=7,markerscale=1,columnspacing=.8,handletextpad=.4)
        export(fig,"supplementary/figure_S2_top10_direction")


def memory_records():
    rows=[]
    for r in load_resources():
        f=r["fit"]
        rows.append(dict(track=r["track"],board=r["board"],dataset=r["dataset"],model=r["model"],seed=r["seed"],
                         training_s=f["training_seconds"],inference_s=f["inference_seconds"],
                         cpu_process_s=f["cpu_process_seconds"],host_gib=f["peak_rss_kib"]/1024**2,
                         npu_gib=f["peak_npu_allocated_bytes"]/1024**3 if f.get("peak_npu_allocated_bytes") is not None else np.nan,
                         cpu_cores=len(r["cpu_resource_lease"]["cores"]),npu_assigned=f.get("card") is not None,
                         backend=f.get("backend",""),fit_sha256=r["fit_sha256"]))
    data=pd.DataFrame(rows)
    data.to_csv(SOURCE/"figure_S3_recorded_resources.csv",index=False)
    assert len(data)==546 and data.npu_gib.notna().sum()==414
    with style_context():
        fig=cns.figure(180,200,unit="mm")
        board_legend(fig)
        for j,(field,title) in enumerate([("host_gib","Peak host process RSS"),("npu_gib","Peak NPU allocated memory")]):
            ax=fig.add_axes([.18+j*.45,.30,.32,.59])
            label_panel(ax,"ab"[j]); panel_title(ax,title)
            for i,m in enumerate(MODELS):
                group=data[data.model==m]
                for b in BOARDS:
                    selected=group[group.board==b].dropna(subset=[field])
                    y=i+(-.16 if b=="best" else .16)
                    ax.scatter(selected[field],[y]*len(selected),s=11,marker="o" if b=="best" else "^",
                               facecolors=MODEL_COLORS[m] if b=="best" else "white",
                               edgecolors=MODEL_COLORS[m],lw=.55,alpha=.8)
                if field=="npu_gib":
                    ax.text(1.02,i,f"{group[field].notna().sum()}/{len(group)}",
                            transform=ax.get_yaxis_transform(),fontsize=6.2,va="center",color="#53646F")
            ax.set(ylim=(23.5,-.5),xlabel="GiB",xlim=(-.3,data[field].max()*1.08))
            ax.set_yticks(range(24),MODELS if j==0 else [""]*24)
            if j==0:
                for tick,m in zip(ax.get_yticklabels(),MODELS):
                    tick.set_color(MODEL_COLORS[m]); tick.set_fontweight("bold")
        ax=fig.add_axes([.18,.10,.73,.10])
        label_panel(ax,"c"); panel_title(ax,"Recorded field coverage")
        fields=[("Training",546),("Inference",546),("Host RSS",546),("NPU allocation",414)]
        ax.barh(range(4),[546]*4,height=.68,color="#E9EEF1")
        ax.barh(range(4),[v for _,v in fields],height=.68,color="#7B98A9")
        for i,(_,v) in enumerate(fields): ax.text(v+5,i,f"{v}/546",va="center",fontsize=7)
        ax.set(yticks=range(4),yticklabels=[k for k,_ in fields],xlim=(0,620),xticks=[0,200,400,546])
        ax.invert_yaxis()
        fig.text(.18,.023,"NPU columns include recorded zeros; absent values remain missing. Right labels show available / scored.",fontsize=6.5,color="#53646F")
        export(fig,"supplementary/figure_S3_recorded_memory")


if __name__=="__main__":
    full_performance()
    top10_direction()
    memory_records()
