"""Assemble figure-only vectors and source checks; never create caption pages."""
from pathlib import Path
import hashlib,json,math,subprocess,io,re
from pypdf import PdfReader,PdfWriter,Transformation
from reportlab.pdfgen import canvas

ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_pdf(writer,path):
    temp=path.with_suffix('.updating.pdf')
    with temp.open('wb') as f:writer.write(f)
    temp.replace(path)
def combine(entries,path):
    writer=PdfWriter()
    for e in entries:
        label=('Figure ' if e['main'] else 'Supplementary Figure S')+e['number']
        writer.append(str(ROOT/(e['stem']+'.pdf')),outline_item=label+' | '+e['title'])
    write_pdf(writer,path);assert len(PdfReader(path).pages)==len(entries)


def overview(entries,path,cols):
    width=cols*270+36;height=math.ceil(len(entries)/cols)*355+80
    labels=io.BytesIO();c=canvas.Canvas(labels,pagesize=(width,height));c.setFont('Helvetica-Bold',16);c.drawCentredString(width/2,height-23,'VirtualCell BenchMaker | Revised figure architecture')
    for i,e in enumerate(entries):
        x=18+(i%cols)*270;y=height-40-(i//cols)*355;c.setFont('Helvetica-Bold',10);c.drawString(x+4,y-13,('Fig. ' if e['main'] else 'Fig. S')+e['number'])
    c.save();writer=PdfWriter();page=writer.add_blank_page(width=width,height=height)
    for i,e in enumerate(entries):
        p=PdfReader(ROOT/(e['stem']+'.pdf')).pages[0];w=float(p.mediabox.width);h=float(p.mediabox.height);s=min(250/w,320/h);x=18+(i%cols)*270+(270-w*s)/2;y=height-40-(i//cols)*355-25-h*s
        page.merge_transformed_page(p,Transformation().scale(s).translate(x,y))
    page.merge_page(PdfReader(io.BytesIO(labels.getvalue())).pages[0]);write_pdf(writer,path)
    subprocess.run(['pdftoppm','-r','120','-singlefile','-png',str(path),str(path.with_suffix(''))],check=True,capture_output=True)

def main():
    from common_v2 import clean_text
    cat=json.loads((ROOT/'figure_catalog.json').read_text(encoding='utf-8'))
    for e in cat:
        for key in ['title','claim','caption']:e[key]=clean_text(e[key])
    mains=sorted([e for e in cat if e['main'] and int(e['number'])<=6],key=lambda e:int(e['number']));supps=sorted([e for e in cat if not e['main']],key=lambda e:int(e['number']))
    assert [int(e['number']) for e in mains]==list(range(1,7))
    assert [int(e['number']) for e in supps]==list(range(1,33))
    cat=mains+supps;(ROOT/'figure_catalog.json').write_text(json.dumps(cat,indent=2),encoding='utf-8')
    checks=[]
    for e in cat:
        p=ROOT/(e['stem']+'.pdf');r=PdfReader(p);assert len(r.pages)==1 and len(r.pages[0].images)==0,p
        assert '<image' not in p.with_suffix('.svg').read_text(encoding='utf-8'),p
        # CNSPlots multipanels finalize their height during export; record the
        # actual vector page geometry rather than the pre-export canvas size.
        e['size_mm']=[round(float(v)*25.4/72,4) for v in (r.pages[0].mediabox.width,r.pages[0].mediabox.height)]
        checks.append(dict(figure=('Fig.' if e['main'] else 'Fig.S')+e['number'],stem=e['stem'],vector_pdf_images=0,width_mm=round(float(r.pages[0].mediabox.width)*25.4/72,3),height_mm=round(float(r.pages[0].mediabox.height)*25.4/72,3)))
    (ROOT/'figure_catalog.json').write_text(json.dumps(cat,indent=2),encoding='utf-8')
    for entries,stem in [(mains,'main_figures'),(supps,'supplementary_figures'),(cat,'all_figures')]:
        if stem=='main_figures' and (ROOT/'main_figures.pdf').exists():
            approved=json.loads((ROOT/'approved_main_manifest.json').read_text())['files']
            if all(approved.get(e['stem']+'.pdf')==sha(ROOT/(e['stem']+'.pdf')) for e in entries):continue
        combine(entries,ROOT/(stem+'.pdf'))
        overview(entries,ROOT/(stem+'_overview.pdf'),3 if stem=='main_figures' else 4)
    # Remove superseded publication products only inside this explicitly named suite.
    valid={Path(e['stem']).as_posix() for e in cat}
    for folder,prefix in [(ROOT,'fig'),(ROOT/'supplementary','subfig')]:
        for p in folder.iterdir():
            if p.is_file() and re.fullmatch(prefix+r'\d+_.+\.(pdf|svg|png)',p.name) and p.with_suffix('').relative_to(ROOT).as_posix() not in valid:
                assert p.resolve().is_relative_to(ROOT.resolve());p.unlink()
    names={Path(e['stem']).name+'.png' for e in cat}
    for p in (ROOT/'previews').glob('*.png'):
        if p.name not in names:p.unlink()
    for p in list(ROOT.glob('*_with_legends.pdf'))+[ROOT/'FIGURE_LEGENDS.md',ROOT/'SUPPLEMENTARY_LEGENDS.md']:
        if p.exists():p.unlink()
    work=ROOT/'review_pages'
    if work.exists():
        for pattern in ['caption_*.pdf','*_labels.pdf']:
            for p in work.glob(pattern):p.unlink()
        if not any(work.iterdir()):work.rmdir()
    snapshot=json.loads((ROOT/'frozen_input_manifest.json').read_text(encoding='utf-8'))
    for r in snapshot['inputs']:assert sha(ROOT/'inputs_repository'/r['path'])==r['sha256'],r['path']
    files=[p for p in ROOT.glob('*.py')]+list((ROOT/'source_data').glob('*.csv'))
    files += [p for p in ROOT.glob('*.md') if p.name!='ACTIVE_WORK.md']+[ROOT/'requirements.txt',ROOT/'figure_catalog.json',ROOT/'frozen_input_manifest.json',ROOT/'approved_main_manifest.json',ROOT/'supplement_visual_profile.json',ROOT/'main_visual_profile.json']
    files+=list(ROOT.glob('fig*.pdf'))+list(ROOT.glob('fig*.svg'))+list(ROOT.glob('fig*.png'))
    files+=list((ROOT/'supplementary').glob('*.pdf'))+list((ROOT/'supplementary').glob('*.svg'))+list((ROOT/'supplementary').glob('*.png'))
    files+=list(ROOT.glob('*figures*.pdf'))+list(ROOT.glob('*overview.png'))+list((ROOT/'previews').glob('*.png'))
    # Keep the evidence tables and their provenance in subsequent offline builds.
    previous=ROOT/'artifact_manifest.json'
    if previous.exists():
        prior=json.loads(previous.read_text(encoding='utf-8'))
        files.extend(ROOT/name for name in prior.get('artifact_sha256',{}) if (ROOT/name).is_file())
    for name in ['methods_revision_20261204','caption_revision_20261205','final_polish_20261205','supplementary_tables']:
        files.extend(p for p in (ROOT/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc')
    record=dict(scope='Figure reorganization and visualization only',main_figures=6,supplementary_figures=32,total_figures=38,cnsplots='0.8.0',new_model_training=False,new_experiments=False,new_statistical_tests=False,original_final_fairness_audit='PENDING',checks=checks,artifact_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(set(files))})
    (ROOT/'artifact_manifest.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps({'status':'FIGURE_SUITE_ASSEMBLED','main':6,'supplementary':32,'all_pages':38,'standalone_caption_pages':0}),flush=True)

if __name__=='__main__':main()
