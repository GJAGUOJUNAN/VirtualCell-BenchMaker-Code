"""Render actual PDFs, assemble vector review PDFs with captions, and write contact sheets."""
import io
import json
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape
from PIL import Image,ImageOps,ImageDraw
from pypdf import PdfReader,PdfWriter,Transformation
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from common import *


def supplement_metadata():
    records=[
        dict(number="S1",stem="supplementary/figure_S1_full_performance",height_mm=245,panels=8,
             title="Complete strong-baseline comparison across all task classes",
             caption="All 96 model–dataset definitions on each budget board are shown in fixed task blocks. Each numerical cell is the arithmetic three-seed mean MSE ratio relative to the corresponding strong simple baseline. Colours encode log2 ratios with a shared asymmetric scale from −1 through zero to 18; printed ratios retain the numerical magnitude. Outlines mark improvement in all three seeds. Native NA and fair-condition NA entries have no numerical score and are explicitly labelled NA and cNA. There are 182 scored cells, eight native-NA cells across the two boards and two 12 h conditional-NA model cells. Model-specific test-unit aggregation and the frozen task endpoints are retained. Exact unrounded values and score disposition are provided as source data."),
        dict(number="S2",stem="supplementary/figure_S2_top10_direction",height_mm=100,panels=3,
             title="Direction accuracy on the top 10% of observed gene shifts",
             caption="The 102 existing model–board–seed summaries for the top 10% of absolute observed query-referenced gene shifts are shown for D029, D036 and D045. Model colours and budget shapes follow Fig. 6. Axes share limits, and the horizontal and vertical lines mark zero direction gap and strong-baseline MSE parity. Frozen gene selection, tie handling and zero-change rules are retained. The complete source table contains both gene fractions, comprising 204 summaries."),
        dict(number="S3",stem="supplementary/figure_S3_recorded_memory",height_mm=200,panels=3,
             title="Measured memory consumption and resource-record coverage",
             caption="a,b, Process peak host RSS and recorded NPU peak allocated memory for the 546 scored repeats. Each symbol is one existing fit record, positioned on its model row and budget lane without changing its measured value. Colours denote models; circles and open triangles denote 12 h and 30 min. Coincident observations are retained. Host RSS is converted from Linux KiB and NPU memory from bytes to GiB. Host memory is available for all 546 repeats; NPU allocation fields are available for 414, including recorded zeros. Absent values have no numerical point. Counts at right indicate available/scored records per model. c, Coverage of the common timing and memory fields. Process RSS and NPU allocator peaks differ from full-machine or reserved-device memory. Raw timing, CPU process time, eight-core lease counts, NPU assignment and backend descriptions are also supplied as source data.")
    ]
    coverage=pd.read_csv(SOURCE/"figure_7_resource_coverage.csv",dtype={"unit_counts":str})
    index=4
    for task in TASKS:
        for dataset in sorted(coverage.loc[coverage.track==task,"dataset"].unique()):
            rows=coverage[coverage.dataset==dataset].set_index("board")
            comparable=rows.common_workload.all()
            note=("Frontiers are drawn within each hardware allocation on the existing common test scope." if comparable
                  else "Models have different scored-unit coverage; unit counts appear in labels and no common frontier is drawn.")
            records.append(dict(number=f"S{index}",stem=f"supplementary/cost_atlas/{dataset}",height_mm=160,panels=4,
                                title=f"Recorded performance–cost comparisons on {dataset}",
                                caption=f"Top row: 12 h. Bottom row: 30 min. Left: charged training/preparation time. Right: recorded inference time. "
                                f"The page contains {int(rows.loc['best','scored_repeats'])} scored 12 h repeats and {int(rows.loc['budget','scored_repeats'])} scored 30 min repeats. "
                                "Points are three-seed means; intervals span observed seed ranges. Model colours, allocation shapes and peak host RSS areas follow Fig. 7. "
                                "Both boards share axis ranges within this dataset. Solid/dashed staircases, when present, describe CPU/CPU-plus-NPU observed nondominated points, "
                                "and dotted lines indicate strong-baseline parity. Thin text leaders carry no statistical meaning. "
                                +note+" Timing follows the original final-fit scope and charged preparation rules. Values are not normalized for comparison across datasets."))
            index+=1
    (OUT/"supplementary_captions.json").write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
    return records


def merge_pages(records,path):
    writer=PdfWriter()
    for record in records:
        writer.append(OUT/f"{record['stem']}.pdf")
    writer.write(path)
    writer.close()


def review_with_captions(records,path,prefix):
    from matplotlib.font_manager import findfont
    from matplotlib.font_manager import FontProperties
    pdfmetrics.registerFont(TTFont("FigureArial",findfont(FontProperties(family="Arial"))))
    pdfmetrics.registerFont(TTFont("FigureArialBold",findfont(FontProperties(family="Arial",weight="bold"))))
    title_style=ParagraphStyle("FigureTitle",fontName="FigureArialBold",fontSize=10,leading=13)
    caption_style=ParagraphStyle("FigureCaption",fontName="FigureArial",fontSize=8,leading=10)
    writer=PdfWriter()
    W,H=A4
    margin=34
    for r in records:
        chart=PdfReader(OUT/f"{r['stem']}.pdf").pages[0]
        title=Paragraph(escape(f"{prefix} {r['number']} | {r['title']}"),title_style)
        caption=Paragraph(escape(r["caption"]),caption_style)
        tw,th=title.wrap(W-2*margin,H)
        cw,ch=caption.wrap(W-2*margin,H)
        available=H-2*margin-th-ch-18
        scale=min(1,(W-2*margin)/float(chart.mediabox.width),available/float(chart.mediabox.height))
        height=float(chart.mediabox.height)*scale
        x=(W-float(chart.mediabox.width)*scale)/2
        y=H-margin-th-7-height
        assert y-8-ch>=margin-1
        layer=io.BytesIO()
        canvas=Canvas(layer,pagesize=A4)
        title.drawOn(canvas,margin,H-margin-th)
        caption.drawOn(canvas,margin,y-8-ch)
        canvas.setFont("FigureArial",6.5)
        canvas.setFillColorRGB(.42,.47,.51)
        canvas.drawRightString(W-margin,15,"VirtualCell-BenchMaker · frozen-results figure review")
        canvas.save()
        writer.add_page(PdfReader(layer).pages[0])
        page=writer.pages[-1]
        page.merge_transformed_page(chart,Transformation().scale(scale).translate(x,y),over=False)
    writer.write(path)
    writer.close()


def main():
    mains=json.loads((OUT/"captions.json").read_text(encoding="utf-8"))
    supplements=supplement_metadata()
    for records,title,filename in [(mains,"Main figure legends","FIGURE_LEGENDS.md"),
                                    (supplements,"Supplementary figure legends","SUPPLEMENTARY_LEGENDS.md")]:
        text="# "+title+"\n\n"
        for r in records:
            text+=f"## {'Fig.' if records is mains else 'Supplementary Fig.'} {r['number']} | {r['title']}\n\n{r['caption']}\n\n"
        (OUT/filename).write_text(text,encoding="utf-8")
    merge_pages(mains,OUT/"main_figures.pdf")
    merge_pages(supplements,OUT/"supplementary_figures.pdf")
    review_with_captions(mains,OUT/"main_figures_with_legends.pdf","Fig.")
    review_with_captions(supplements,OUT/"supplementary_with_legends.pdf","Supplementary Fig.")
    root=OUT/"previews/pdf_render"
    root.mkdir(parents=True,exist_ok=True)
    for r in mains+supplements:
        prefix=root/r["stem"]
        prefix.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(["pdftoppm","-scale-to","1500","-singlefile","-png",str(OUT/f"{r['stem']}.pdf"),str(prefix)],check=True)
    review_dir=OUT/"previews/with_legends"
    review_dir.mkdir(exist_ok=True)
    subprocess.run(["pdftoppm","-scale-to","1500","-png",str(OUT/"main_figures_with_legends.pdf"),str(review_dir/"main")],check=True)
    subprocess.run(["pdftoppm","-scale-to","1100","-png",str(OUT/"supplementary_with_legends.pdf"),str(review_dir/"supp")],check=True)
    sheet=Image.new("RGB",(1800,3*865),"#E8EDF0")
    draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(mains):
        thumb=ImageOps.contain(Image.open(root/f"{r['stem']}.png").convert("RGB"),(590,825))
        x,y=(i%3)*600,(i//3)*865
        sheet.paste(thumb,(x+(600-thumb.width)//2,y+28))
        draw.text((x+12,y+7),f"Fig. {r['number']}",fill="#2E424F")
    sheet.save(OUT/"previews/main_contact_sheet.png")
    sheet=Image.new("RGB",(1350,6*645),"#E8EDF0")
    draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(supplements):
        path=review_dir/f"supp-{i+1:02d}.png"
        thumb=ImageOps.contain(Image.open(path).convert("RGB"),(440,617))
        x,y=(i%3)*450,(i//3)*645
        sheet.paste(thumb,(x+(450-thumb.width)//2,y+25))
        draw.text((x+10,y+5),r["number"],fill="#2E424F")
    sheet.save(OUT/"previews/supplementary_contact_sheet.png")
    print(f"Rendered {len(mains)} main figures and {len(supplements)} supplements; vector review PDFs include captions.",flush=True)

if __name__=="__main__":
    main()
