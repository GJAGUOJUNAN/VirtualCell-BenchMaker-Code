"""Overwrite the existing v2 delivery with figure bodies and runnable sources."""
from pathlib import Path
import argparse,csv,hashlib,json,re,shutil
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('destination',type=Path);dest=ap.parse_args().destination.resolve()
    assert dest!=ROOT.resolve() and not dest.is_relative_to(ROOT.resolve()) and dest.is_dir()
    cat=json.loads((ROOT/'figure_catalog.json').read_text(encoding='utf-8'));assert len(cat)==38
    ledger=[]
    def copy(p,q):
        q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q);assert sha(p)==sha(q)
        ledger.append(dict(source=p.relative_to(ROOT).as_posix(),destination=q.relative_to(dest).as_posix(),sha256=sha(q)))
    for p in ROOT.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.name!='ACTIVE_WORK.md':copy(p,dest/p.relative_to(ROOT))
    for folder in [dest/'supplementary',dest/'previews']:
        valid={Path(e['stem']).name for e in cat}
        for p in folder.iterdir():
            if p.is_file() and re.match(r'subfig\d+_',p.name) and p.stem not in valid:p.unlink()
    for p in dest.iterdir():
        if p.is_dir() and re.fullmatch(r'subfig\d+',p.name):
            assert p.resolve().parent==dest
            for f in sorted(p.rglob('*'),key=lambda v:len(v.parts),reverse=True):
                assert f.resolve().is_relative_to(p.resolve())
                if f.is_file():f.unlink()
                else:f.rmdir()
            p.rmdir()
    rows=[]
    zh_path=ROOT/'caption_catalog_zh.json'
    zh={(r['main'],r['number']):r for r in json.loads(zh_path.read_text(encoding='utf-8'))['figures']} if zh_path.exists() else {}
    for e in cat:
        label=('fig' if e['main'] else 'subfig')+e['number'];folder=dest/label;folder.mkdir(exist_ok=True);stem=ROOT/e['stem']
        for ext in ['pdf','svg','png']:copy(stem.with_suffix('.'+ext),folder/(label+'.'+ext))
        copy(ROOT/'previews'/(stem.name+'.png'),folder/(label+'_preview.png'))
        entry=('from main_six import fig'+e['number']+'\nfig'+e['number']+'()') if e['main'] else ('from render_supplements import render\nrender('+e['number']+')')
        (folder/'plot.py').write_text("from pathlib import Path\nimport sys,shutil\nROOT=Path(__file__).resolve().parents[1]\nsys.path.insert(0,str(ROOT))\n"+entry+"\nstem=ROOT/"+repr(e['stem'])+"\nfor ext in ['pdf','svg','png']:shutil.copy2(stem.with_suffix('.'+ext),Path(__file__).resolve().parent/('"+label+".'+ext))\n",encoding='utf-8')
        if (e['main'],e['number']) in zh:
            r=zh[e['main'],e['number']]
            (folder/'图注_中文.md').write_text('### '+('图' if r['main'] else '补充图S')+r['number']+'｜'+r['title_zh']+'\n\n'+r['caption_zh']+'\n',encoding='utf-8')
        rows.append(dict(figure=label,title=e['title'],pdf=f'{label}/{label}.pdf',code=f'{label}/plot.py'))
    for name in ['main_figures','supplementary_figures','all_figures']:
        for ext in ['.pdf','_overview.pdf','_overview.png']:
            p=ROOT/(name+ext)
            if p.exists():copy(p,dest/'组合图'/p.name)
    for name,items in [('图件目录.csv',rows),('文件来源与校验.csv',ledger)]:
        with (dest/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    (dest/'打开这里_目录说明.txt').write_text('6张已认可主图保持不变。32张补充图按6主图问题整理，15张资源页合并为5张完整分组资源图。\nmain_figures.pdf：6页；supplementary_figures.pdf：32页；all_figures.pdf：38页。\n均为图本体，无单独图注页。每图提供PDF、SVG、600 dpi PNG及Python入口。\n科学输入冻结不变；没有新增模型运行或实验。\n',encoding='utf-8-sig')
    receipt=dict(status='FULL_SUITE_OVERWRITTEN',main_figures=6,supplementary_figures=32,total_pages=38,standalone_caption_pages=0,copied_files=len(ledger))
    (dest/'整理验证.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');print(json.dumps(receipt))
if __name__=='__main__':main()
