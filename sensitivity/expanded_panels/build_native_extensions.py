"""Relocate native adapters without changing model/loss/training definitions."""
from pathlib import Path
import hashlib,json
F=Path('benchmark_inputs')
OUT=Path('sensitivity/expanded_panels')
sources={'GPerturb':'gperturb_native_trial_v2.py','GEARS':'gears_native_trial.py'}
records=[]
for model,name in sources.items():
 source=F/'code'/name;original=source.read_text()
 token='F=Path(__file__).resolve().parents[1]'
 assert original.count(token)==1
 text=original.replace(token,"F=Path(os.environ['VCB_EXTENSION_ROOT'])")
 prefix="import sys\nsys.path.insert(0,"+repr(str(F/'code'))+")\n"
 target=OUT/'code'/('extension_'+model+'.py');target.write_text(prefix+text)
 records.append({'model':model,'original_adapter':str(source),'original_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'extension_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'modifications':['add original helper directory to Python module path','redirect artifact and panel root using VCB_EXTENSION_ROOT'],'native_model_loss_optimizer_and_stopping_rules_changed':False})
(OUT/'adapter_provenance.json').write_text(json.dumps(records,indent=2))
inventory=json.loads((OUT/'panel_inventory.json').read_text());jobs=[];orig=[]
for p in inventory:
 d=p['dataset'];g=p['genes'];root=OUT/'jobs'/d/str(g);(root/'sources').mkdir(parents=True,exist_ok=True)
 (root/'sources/Panel_Inventory.json').write_text(json.dumps([p],indent=2))
 for model in sources:
  candidate_file=F/'configs'/f'{model}_budget_{d}_selected.json';cfg=json.loads(candidate_file.read_text());candidate=cfg['selected_candidate']
  for seed in [11017,22039,33071]:
   if g==256:
    possible=list((F/'runs/budget'/f'{d}_{model}').glob(f'repeat_c{candidate}_s{seed}*/fit.json'))
    orig.append({'model':model,'dataset':d,'genes':g,'seed':seed,'candidate':candidate,'candidate_records':[str(q) for q in possible]});continue
   jobs.append({'model':model,'dataset':d,'genes':g,'seed':seed,'candidate':candidate,'candidate_source':str(candidate_file),'root':str(root),'script':str(OUT/'code'/('extension_'+model+'.py')),'budget':'30 min','nominal_cap_seconds':1800,'new_hyperparameter_search':False})
(OUT/'jobs.json').write_text(json.dumps(jobs,indent=2));(OUT/'original_256_candidate_records.json').write_text(json.dumps(orig,indent=2))
(OUT/'extension_protocol.json').write_text(json.dumps({'purpose':'post hoc sensitivity to the evaluated gene space','datasets':{'D036':[256,512,1000,2000],'D045':[256,512,1000,1187]},'models':['GEARS','GPerturb'],'seeds':[11017,22039,33071],'new_fits':len(jobs),'reference_256':'original scored 30 min fits, identified by frozen fit hashes at scoring','fixed_candidate':'original validation-selected 256-gene configuration, no new HPO','selection':'original validation-based checkpoint rules; expanded-panel baseline selected only on validation','interpretation':'local sensitivity in two result-selected models and two datasets, not a re-run of the 24-model benchmark','D045_2000':'unavailable: processed source has only1187 genes','test_expression_used_for_training':False},indent=2))
print('EXTENSION_JOBS',len(jobs),flush=True)
