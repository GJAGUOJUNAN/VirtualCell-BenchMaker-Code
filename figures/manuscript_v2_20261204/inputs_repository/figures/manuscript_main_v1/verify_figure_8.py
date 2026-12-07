"""Read-only, standard-library check of the external main figure's frozen inputs."""
import csv
import hashlib
import json
from pathlib import Path
import struct

ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1];NAME='figure_8_external_validation'
m=json.loads((ROOT/(NAME+'_manifest.json')).read_text(encoding='utf-8'))
assert m['cnsplots']=='0.8.0' and m['primary_models']==22 and m['primary_native_fit_scores']==135
for name,expected in m['sources_sha256'].items():
    assert hashlib.sha256((REPO/name).read_bytes()).hexdigest()==expected,name
with (ROOT/'source_data'/(NAME+'_seed_ratios.csv')).open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
assert len(rows)==69 and len({r['model'] for r in rows})==22
assert not {'CellOracle','RegVelo'}&{r['model'] for r in rows}
assert len({(r['study'],r['model'],r['seed']) for r in rows})==69
for study,model in {(r['study'],r['model']) for r in rows}:
    assert {int(r['seed']) for r in rows if (r['study'],r['model'])==(study,model)}=={11017,22039,33071}
review=json.loads((ROOT/(NAME+'_review.json')).read_text(encoding='utf-8'))
assert review['full_pdf_and_reduced_png_visually_checked']
for name,expected in review['artifact_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
assert '<image' not in (ROOT/(NAME+'.svg')).read_text(encoding='utf-8')
w,h=struct.unpack('>II',(ROOT/(NAME+'.png')).read_bytes()[16:24])
assert abs(w-180/25.4*600)<2 and abs(h-235/25.4*600)<2
print(json.dumps({'status':'EXTERNAL_MAIN_FIGURE_PASS','primary_models':22,'model_study_cases':23,'seed_points':69,'cnsplots':'0.8.0'}))
