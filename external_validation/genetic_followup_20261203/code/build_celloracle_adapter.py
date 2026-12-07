"""Native mouse promoter CellOracle, one TF intervention at a time."""
import ast,hashlib,json
from pathlib import Path
from build_native_adapters import replace_one
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1]

def main():
    source=REPO/'training_snapshot/code/celloracle_native_trial_v2.py';text=source.read_text(encoding='utf-8')
    text=replace_one(text,"choices=['D055','D060'],required=True","required=True")
    text=replace_one(text,"manifest=panel['manifest'];",'')
    start=text.index("  if a.dataset=='D060':");stop=text.index("  ids=np.flatnonzero",start)
    text=text[:start]+"  tr=frozen_tr;q=frozen_q;prior=Path(panel['CellOracle_prior']);targets=['Maf','Lhx3','Myod1'];assert set(targets)<=set(panel['targets'])\n"+text[stop:]
    text=replace_one(text,'def predict(values,cell_ids):','def predict(values,cell_ids,target):')
    text=replace_one(text,'perturb_condition={t:0 for t in targets}','perturb_condition={target:0}')
    start=text.index("  val_mask=np.isin");stop=text.index('  record=dict',start)
    text=text[:start]+'''  errors=[]
  for animal in sorted(set(map(str,val['mouse']))):
   mask=(val['mouse']==animal)&(val['label']=='control');assert mask.sum()==32
   for target in targets:
    truth=(val['mouse']==animal)&(val['label']==target);assert truth.sum()==32
    pred=predict(val['x'][mask],val['cell_id'][mask],target)
    errors.append(float(np.mean((pred.astype(np.float64).mean(0)-val['x'][truth].astype(np.float64).mean(0))**2)))
  vm=float(np.mean(errors))
'''+text[stop:]
    text=replace_one(text,"limits='Native CPU CellOracle; same curated priors and accepted expanded D060 input/projection. Frozen KO validation RNA evaluates only. WT/KO batch confounding D055 and same-library D060 limits retained; input information differs across native models.'",
       "limits='Native CPU CellOracle with public mm10 promoter motif prior, training animals controls only; known single TF interventions in held-out animals, one Flexpool. Three TF targets; compare TF-matched baseline only.'")
    old="   tic=time.monotonic();prediction=predict(q['x'],q['cell_id']);np.savez_compressed(out/'predictions.npz',pred=prediction[None],labels=np.asarray(manifest['test_target']),genes=frozen_tr['genes'],query_control=frozen_q['x']);record['inference_seconds']=time.monotonic()-tic"
    new="""   tic=time.monotonic();outputs=[]
   for target in targets:
    prediction=np.empty_like(q['x'],dtype=np.float32)
    for animal in sorted(set(map(str,q['mouse']))):
     mask=q['mouse']==animal;prediction[mask]=predict(q['x'][mask],q['cell_id'][mask],target)
    outputs.append(prediction)
   np.savez_compressed(out/'predictions.npz',pred=np.asarray(outputs),labels=np.asarray(targets),genes=frozen_tr['genes'],query_control=frozen_q['x'],query_cell_id=q['cell_id'],query_mouse=q['mouse']);record['inference_seconds']=time.monotonic()-tic"""
    text=replace_one(text,old,new)
    compile(text,str(source),'exec');dest=ROOT/'adapters/CellOracle_cpu.py';dest.write_text(text,encoding='utf-8',newline='\n')
    manifest=ROOT/'adapters/provenance.json';rows=json.loads(manifest.read_text(encoding='utf-8'));assert not any(r['model']=='CellOracle' for r in rows)
    rows.append(dict(model='CellOracle',backend='cpu',file=dest.name,frozen_source=str(source.relative_to(REPO)),frozen_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),adapted_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        changed='Actual mm10 motif input; three TF interventions simulated separately; mouse-aware validation and query. Original native ridge/PCA/imputation/three-step propagation retained.',native_sampler_preserved=True,model_outcome_selection=False))
    manifest.write_text(json.dumps(rows,indent=2),encoding='utf-8');print(json.dumps(dict(adapters=len(rows),compiled=True)))

if __name__=='__main__':main()
