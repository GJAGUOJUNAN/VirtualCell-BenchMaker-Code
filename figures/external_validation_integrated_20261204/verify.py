"""Read-only check of source hashes, figure inventory and retained detail exports."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
manifest=json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))
for name,expected in manifest['sources_sha256'].items():
    assert hashlib.sha256((REPO/name).read_bytes()).hexdigest()==expected,name
review=json.loads((ROOT/'visual_review.json').read_text(encoding='utf-8'))
for name,expected in review['artifact_sha256'].items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
assert review['combined_pdf_pages']==10 and review['all_combined_pages_rendered_and_inspected']
for name in ['EXT01_external_performance_overview','EXT02_recorded_computational_resources']:
    assert '<image' not in (ROOT/(name+'.svg')).read_text(encoding='utf-8')
    assert all((ROOT/(name+'.'+ext)).stat().st_size>1000 for ext in ['pdf','svg','png'])
assert len(list((ROOT/'supplementary').glob('*.pdf')))==8
print(json.dumps({'status':'FROZEN_SOURCE_AND_EXPORT_CHECK_PASS','overview_figures':2,'supporting_figures':8,'new_model_fits':0}))
