"""Figure 7. The four-task cost figure; source table covers every scored repeat."""
from cost_utils import make_table,draw_panel,legends,pareto_points,PHASES,PANEL_CHECKS,EXAMPLES
from common import *

def main():
    PANEL_CHECKS.clear()
    data=make_table()
    data.to_csv(SOURCE/"figure_7_all_observed_costs.csv",index=False)
    fronts=[]
    for (dataset,board,hardware),group in data.groupby(["dataset","board","hardware"]):
        if not group.common_workload.all(): continue
        for x,_ in PHASES:
            for r in pareto_points(group,x).itertuples():
                fronts.append(dict(dataset=dataset,board=board,hardware=hardware,phase=x,model=r.model,
                                   cost=getattr(r,x),relative_mse=r.ratio))
    pd.DataFrame(fronts).to_csv(SOURCE/"figure_7_pareto_points.csv",index=False)
    with style_context():
        fig=cns.figure(180,245,unit="mm")
        fig.text(.10,.98,"Observed performance–cost trade-offs · 12 h",fontsize=10,fontweight="bold")
        for i,dataset in enumerate(EXAMPLES):
            selected=data[(data.dataset==dataset)&(data.board=="best")]
            for j in range(2):
                ax=fig.add_axes([.10+j*.49,.785-i*.21,.37,.14])
                draw_panel(ax,selected,selected,j,"abcdefgh"[i*2+j])
                task=selected.iloc[0].track
                title=panel_title(ax,f"{dataset} · {TASKS[task][0]} · {'train' if j==0 else 'predict'}")
                title.set_color(TASK_COLORS[task])
        legends(fig)
        export(fig,"figure_7_compute_tradeoffs")
    pd.DataFrame(PANEL_CHECKS).to_csv(SOURCE/"figure_7_panel_limits.csv",index=False)

if __name__=="__main__":
    main()
