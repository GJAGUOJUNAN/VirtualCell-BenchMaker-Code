"""Copy frozen plotting inputs only; never package model executables/weights/raw RNA."""
from pathlib import Path
import hashlib,json,shutil

OUT=Path(__file__).resolve().parent;PROJECT=OUT.parents[1];DEST=OUT/'inputs_repository'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    sources=set()
    def include(folder,suffixes,recursive=True):
        root=PROJECT/folder
        for p in (root.rglob('*') if recursive else root.glob('*')):
            if p.is_file() and p.suffix.lower() in suffixes and '__pycache__' not in p.parts:sources.add(p)
    include('figures/manuscript_main_v1',{'.py','.json','.csv'},False)
    include('figures/manuscript_main_v1/source_data',{'.csv','.json'})
    include('output',{'.csv','.json'},False)
    for name in ['data/donor_scores.json.gz','figures/source_data/recorded_compute_metadata.json.gz','figures/source_data/provisional_20261126T113343Z.json','closeout.json']:sources.add(PROJECT/name)
    include('external_validation/figures',{'.py','.csv','.json'})
    results=PROJECT/'external_validation/results'
    for p in results.iterdir():
        if p.is_dir() and (p.name=='temporal' or p.name=='fergusson_crisp' or p.name.startswith('tcdd_')):include(p.relative_to(PROJECT),{'.csv','.json'})
    include('external_validation/sources/runtime',{'.json'})
    include('validation/independent/results',{'.csv','.json'})
    include('validation/biological/results',{'.csv','.json'})
    sources.discard(PROJECT/'validation/biological/results/condition_response_scores.csv')
    for phase in ['genetic_followup_20261203','native_completion_20261204']:
        include('external_validation/'+phase+'/figures',{'.py'},False)
        include('external_validation/'+phase+'/results',{'.csv','.json'},False)
        include('external_validation/'+phase+'/protocol',{'.json'})
    for name in ['external_validation/genetic_followup_20261203/sources/Panel_Inventory.json','external_validation/genetic_followup_20261203/sources/atlas_baselines_ready.json']:sources.add(PROJECT/name)
    # New Figure8's overview is a frozen display table, rather than a new analysis.
    sources.add(PROJECT/'figures/external_validation_integrated_20261204/source_data/EXT01_frozen_seed_ratios.csv')
    records=[]
    for p in sorted(sources):
        assert p.is_file(),p;rel=p.relative_to(PROJECT);target=DEST/rel;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert sha(target)==sha(p),('Frozen plotting input changed',rel)
        else:shutil.copyfile(p,target)
        records.append(dict(path=rel.as_posix(),sha256=sha(p),bytes=p.stat().st_size))
    assert not any(Path(r['path']).suffix in ['.pt','.pth','.npz','.h5ad'] for r in records)
    (OUT/'frozen_input_manifest.json').write_text(json.dumps(dict(scope='Existing plotting inputs only; no weights or raw RNA',inputs=records),indent=2),encoding='utf-8')
    print(json.dumps({'frozen_plotting_files':len(records),'total_MiB':round(sum(r['bytes'] for r in records)/1024**2,2)}))

if __name__=='__main__':main()
