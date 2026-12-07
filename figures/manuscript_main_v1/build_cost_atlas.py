"""Optional regeneration of the exhaustive cost atlas from frozen resources only."""
import cnsplots as cns
from pypdf import PdfWriter
from cost_utils import make_table,draw_panel,legends
from common import *

def main():
    data=make_table()
    paths=[]
    with style_context():
        for task in TASKS:
            for dataset in sorted(data.loc[data.track==task,"dataset"].unique()):
                bounds=data[data.dataset==dataset]
                fig=cns.figure(180,160,unit="mm")
                fig.text(.10,.97,f"{dataset} · {TASKS[task][0]}",fontsize=10,fontweight="bold",color=TASK_COLORS[task])
                if not bounds.common_workload.all():
                    fig.text(.10,.925,"Workloads differ: labels show scored units; no joint frontier is drawn.",fontsize=7,color="#8D5E36")
                for i,board in enumerate(BOARDS):
                    selected=bounds[bounds.board==board]
                    for j in range(2):
                        ax=fig.add_axes([.10+j*.49,.61-i*.40,.37,.26])
                        draw_panel(ax,selected,bounds,j,"abcd"[i*2+j])
                        panel_title(ax,f"{BOARD_LABELS[board]} · {'training' if j==0 else 'prediction'}")
                legends(fig,atlas=True,comparable=bool(bounds.common_workload.all()))
                stem=f"supplementary/cost_atlas/{dataset}"
                export(fig,stem)
                paths.append(OUT/f"{stem}.pdf")
    writer=PdfWriter()
    for path in paths: writer.append(path)
    writer.write(OUT/"supplementary/cost_atlas_all_datasets.pdf")
    writer.close()

if __name__=="__main__":
    main()
