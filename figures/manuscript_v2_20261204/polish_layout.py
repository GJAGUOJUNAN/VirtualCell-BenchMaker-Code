"""Physical-layout checks at the figure's final font size; no scientific calculations."""
from pathlib import Path
import itertools,json,re

ROOT=Path(__file__).resolve().parent

def inspect_layout(fig,name):
    fig.canvas.draw();renderer=fig.canvas.get_renderer();result={}
    if name=='Fig2':
        labels=[ax.get_xticklabels() for ax in fig.axes if len(ax.get_xticklabels())==24 and all(t.get_text() for t in ax.get_xticklabels())]
        assert len(labels)==1
        boxes=[t.get_window_extent(renderer) for t in labels[0]]
        result['model_labels']=24
        result['overlapping_model_label_pairs']=int(sum(a.overlaps(b) for a,b in itertools.combinations(boxes,2)))
        assert result['overlapping_model_label_pairs']==0,result
    if name in ['S5','S24']:
        title=next(t for t in fig.texts if t.get_text().startswith(name+' | '))
        subtitle=next(t for t in fig.texts if t.get_text().startswith('Supporting Fig.'))
        result['title_subtitle_gap_px']=round(title.get_window_extent(renderer).y0-subtitle.get_window_extent(renderer).y1,3)
        assert result['title_subtitle_gap_px']>0,result
    if name=='S21':
        cells=[]
        for ax in fig.axes:
            if not ax.collections:continue
            width=ax.bbox.width/abs(ax.get_xlim()[1]-ax.get_xlim()[0])
            for t in ax.texts:
                if re.fullmatch(r'(?:\d*\.)?\d+(?:e-?\d+|k)?',t.get_text()):
                    cells.append((t.get_text(),t.get_window_extent(renderer).width/width))
        result['numeric_cells']=len(cells)
        result['maximum_label_width_over_cell_width']=round(max(v for _,v in cells),4)
        result['labels_exceeding_cell_width']=[t for t,w in cells if w>1]
        assert not result['labels_exceeding_cell_width'],result
    path=ROOT/'final_polish_20261205/layout_checks.json';path.parent.mkdir(exist_ok=True)
    report=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    report[name]=result;path.write_text(json.dumps(report,indent=2),encoding='utf-8')
