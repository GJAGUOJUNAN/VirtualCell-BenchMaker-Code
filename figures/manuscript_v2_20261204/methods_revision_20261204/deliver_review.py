"""Update Chinese documents and review materials, preserving all figure bodies."""
from pathlib import Path
import argparse, hashlib, json, shutil, re, zipfile
OUT=Path(__file__).resolve().parent;SUITE=OUT.parent
DOCS=['METHODS_ZH.md','SUPPLEMENTARY_METHODS_ZH.md','RESULTS_ZH.md','RESULTS_EVIDENCE_ZH.md',
      'FIGURE_CAPTIONS_ZH.md','MAIN_CAPTIONS_ZH.md','SUPPLEMENTARY_CAPTIONS_ZH.md','caption_catalog_zh.json','README.md','REVIEW_REPORT_ZH.md']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--suite-destination',type=Path,required=True)
    ap.add_argument('--manuscript-destination',type=Path,required=True)
    a=ap.parse_args();dest=a.suite_destination.resolve();manuscript=a.manuscript_destination.resolve()
    assert dest!=SUITE.resolve() and (dest/'main_figures.pdf').is_file()
    assert manuscript!=SUITE.resolve() and manuscript.is_dir()
    report=(OUT/'REVIEW_REPORT_ZH.md').read_text(encoding='utf-8')
    def relocate(match):
        url=match.group(1)
        return ']('+url+')' if url.startswith(('https:','http:','#')) else '](methods_revision_20261204/'+url+')'
    (SUITE/'REVIEW_REPORT_ZH.md').write_text(re.sub(r'\]\(([^)]+)\)',relocate,report),encoding='utf-8')
    files=[p for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    manifest=json.loads((SUITE/'artifact_manifest.json').read_text(encoding='utf-8'))
    manifest['scope']='Approved figure bodies plus revised Chinese Methods and saved-output review'
    manifest['methods_review']=dict(client_date='2026-12-04',retrospective_sensitivity=True,
                                    conditional_biological_unit_bootstrap=True,new_model_fits=0,
                                    final_fairness_acceptance='NOT_ESTABLISHED')
    for p in files+[SUITE/n for n in DOCS]:
        manifest['artifact_sha256'][p.relative_to(SUITE).as_posix()]=sha(p)
    (SUITE/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    for p in files:
        for root in [dest,manuscript]:
            target=root/p.relative_to(SUITE);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,target);assert sha(p)==sha(target)
    for name in DOCS+['artifact_manifest.json']:
        shutil.copy2(SUITE/name,dest/name);assert sha(SUITE/name)==sha(dest/name)
    for name in ['METHODS_ZH.md','SUPPLEMENTARY_METHODS_ZH.md','RESULTS_ZH.md','FIGURE_CAPTIONS_ZH.md','REVIEW_REPORT_ZH.md']:
        shutil.copy2(SUITE/name,manuscript/name);assert sha(SUITE/name)==sha(manuscript/name)
    archive=manuscript/'METHODS_review_package_20261204.zip'
    package=[(SUITE/name,name) for name in ['METHODS_ZH.md','SUPPLEMENTARY_METHODS_ZH.md','REVIEW_REPORT_ZH.md']]
    package += [(p,p.relative_to(SUITE).as_posix()) for p in files]
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p,name in package:z.write(p,name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for p,name in package:assert hashlib.sha256(z.read(name)).hexdigest()==sha(p),name
    shutil.copy2(archive,dest/archive.name)
    print(json.dumps(dict(status='METHODS_REVIEW_DELIVERED',review_files=len(files),
                          figure_bodies_copied_or_modified=False,manuscript_file=str(manuscript/'METHODS_ZH.md'),
                          zip_entries=len(package),zip_sha256=sha(archive))))
if __name__=='__main__':main()
