"""Overwrite the designated second-version delivery with figure-only products."""
from pathlib import Path
import argparse,csv,hashlib,json,shutil

ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('destination',type=Path);args=parser.parse_args()
    dest=args.destination.resolve();assert dest!=ROOT and ROOT not in dest.parents
    dest.mkdir(parents=True,exist_ok=True);ledger=[]
    def copy(src,target):
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,target)
        assert sha(src)==sha(target),str(target)
        ledger.append({'source':str(src.relative_to(ROOT)),'destination':str(target.relative_to(dest)),'sha256':sha(target)})
    for src in sorted(ROOT.rglob('*')):
        if not src.is_file() or any(p in ['__pycache__','review_pages','.git'] for p in src.relative_to(ROOT).parts) or src.name=='ACTIVE_WORK.md':continue
        copy(src,dest/src.relative_to(ROOT))
    cat=json.loads((ROOT/'figure_catalog.json').read_text(encoding='utf-8'))
    datasets=['D029','D036','D045','D007','D012','D015','D048','D054','D008','D027','D046','D059','D065','D055','D060']
    index=[]
    for e in cat:
        n=int(e['number']);label=('fig' if e['main'] else 'subfig')+str(n);folder=dest/label;folder.mkdir(exist_ok=True)
        for ext in ['pdf','svg','png']:copy(ROOT/(e['stem']+'.'+ext),folder/(label+'.'+ext))
        copy(ROOT/'previews'/(Path(e['stem']).name+'.png'),folder/(label+'_preview.png'))
        if e['main']:
            module='main_seven';action=f'fig{n}()'
        else:
            module='supporting'
            if n in [1,2,3,19,32,33,34]:action={1:'baseline_support()',2:'direction_support()',3:'memory_support()',19:'frontier_support()',32:'biological_support()',33:'biological_support()',34:'change_agreement()'}[n]
            elif 4<=n<=18:action=f'resource_atlas({datasets[n-4]!r})'
            elif 20<=n<=23:action=f'seed_support({"ABCD"[n-20]!r})'
            elif n>=35:module='extended_support';action=f'main({n})'
            else:module='external_details';action=f'main({n})'
        wrapper='from pathlib import Path\nimport shutil,sys\nROOT=Path(__file__).resolve().parents[1]\nsys.path.insert(0,str(ROOT))\nfrom '+module+' import '+action.split('(')[0]+'\n'+action+'\n'
        wrapper+=f"stem=ROOT/{e['stem']!r}\nfor ext in ['pdf','svg','png']:shutil.copy2(stem.with_suffix('.'+ext),Path(__file__).resolve().parent/({label!r}+'.'+ext))\n"
        (folder/'plot.py').write_text(wrapper,encoding='utf-8')
        selected=[p for p in (ROOT/'source_data').glob('*.csv') if p.name.startswith((f'fig{n}_',f'figure_{n}_'))] if e['main'] else [p for p in (ROOT/'source_data').glob('*.csv') if p.name.startswith((f'subfig{n}_',f'figure_S{n}_'))]
        for p in selected:copy(p,folder/'source_data'/p.name)
        (folder/'SOURCE_DATA.md').write_text('Frozen source data and original renderer inputs are preserved in ../inputs_repository/. Display tables are in ../source_data/. See ../frozen_input_manifest.json and ../inputs_used.json for exact provenance.\n\nThis wrapper renders saved results only. The complete reproducible code is one directory above. Run ../reproduce.py to regenerate the full figure-only publication PDFs.\n',encoding='utf-8')
        index.append(dict(figure=label,title=e['title'],main=e['main'],pdf=f'{label}/{label}.pdf',svg=f'{label}/{label}.svg',png_600dpi=f'{label}/{label}.png',code=f'{label}/plot.py'))
    for filename in ['main_figures.pdf','supplementary_figures.pdf','all_figures.pdf','main_figures_overview.pdf','main_figures_overview.png','supplementary_figures_overview.pdf','supplementary_figures_overview.png']:
        copy(ROOT/filename,dest/'组合图'/filename)
    for filename,rows in [('图件目录.csv',index),('文件来源与校验.csv',ledger)]:
        with (dest/filename).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (dest/'打开这里_目录说明.txt').write_text('新版论文图件：7张主图、40张补充图。\n先打开 组合图/main_figures.pdf；完整合集为 all_figures.pdf。\nfig1–fig7、subfig1–subfig40：PDF、可编辑SVG、600 dpi PNG、预览与绘图入口。\n新版编号只适用于本文件夹；原第二版Fig8移至主图Fig6，原Fig6与Fig9合并为主图Fig7；计算效率移至补充图S38。\nREVIEW_AND_MAPPING.md：原图到新图的映射与每张图的任务。\n输入快照与校验文件完整保留；未训练模型、未新增实验或统计检验。\n',encoding='utf-8-sig')
    # Mirror the same second-version directory; remove superseded figure/caption products.
    expected={row['destination'].replace('\\','/') for row in ledger}
    expected.update(['打开这里_目录说明.txt','图件目录.csv','文件来源与校验.csv','整理验证.json'])
    for e in cat:
        label=('fig' if e['main'] else 'subfig')+e['number']
        expected.update([label+'/plot.py',label+'/SOURCE_DATA.md'])
    for p in sorted(dest.rglob('*'),key=lambda p:len(p.parts),reverse=True):
        assert p.resolve().is_relative_to(dest)
        if p.is_file() and p.relative_to(dest).as_posix() not in expected:p.unlink()
        elif p.is_dir() and not any(p.iterdir()):p.rmdir()
    receipt=dict(status='COPIED_FILES_SHA256_VERIFIED',main_figures=7,supplementary_figures=40,copied_files=len(ledger),current_second_version_overwritten=True,source=str(ROOT),destination=str(dest))
    (dest/'整理验证.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(receipt,ensure_ascii=False))
if __name__=='__main__':main()
