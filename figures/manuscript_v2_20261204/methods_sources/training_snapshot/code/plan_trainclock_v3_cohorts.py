import json,hashlib,time,collections
from pathlib import Path
F=Path(__file__).resolve().parents[1];protocol=json.loads((F/'protocol/effective_protocol.json').read_text());rows=[];aliases=[];selections=[]
for model in ['scDFM','Squidiff']:
 for board in ['budget','best']:
  cap=protocol['training_budget_seconds' if board=='budget' else 'training_best_seconds']
  for pair in (F/'runs'/board).glob('*_'+model):
   fits=[]
   for p in pair.glob('*/fit.json'):
    if p.parent.name.endswith('_trainclock_v3'):continue
    f=json.loads(p.read_text());reason=f.get('stop_reason','');safe=(not any(x in reason.lower() for x in ['budget','wall_time','timeout'])) and reason in ['official_200000_steps','official_100000_steps','predeclared_validation_plateau'] and 0<f.get('training_seconds',0)<cap
    fits.append(dict(path=str(p),trial=p.parent.name,phase='hpo' if p.parent.name.startswith('hpo') else 'repeat',seed=f['seed'],candidate=f['candidate'],safe_same_stop=safe,stop_reason=reason,training_seconds=f['training_seconds'],fit_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),scored=(p.parent/'score_acceptance.json').exists()))
   hpo=[x for x in fits if x['phase']=='hpo'];carry=len(hpo)==3 and {x['candidate'] for x in hpo}=={0,1,2} and all(x['safe_same_stop'] for x in hpo)
   for row in fits:row['carry_forward']=carry and row['safe_same_stop'];row.update(model=model,board=board,dataset=pair.name.split('_')[0]);rows.append(row)
   if carry:
    cfg=F/'configs'/(model+'_'+board+'_'+pair.name.split('_')[0]+'_selected.json')
    if cfg.exists():selections.append(str(cfg))
r=dict(status='READ_ONLY_TRAIN_CLOCK_COHORT_ELIGIBILITY_PLAN',rows=rows,selection_alias_sources=selections,fits_examined=len(rows),fits_safe_carry=sum(x['carry_forward'] for x in rows),current_scores_examined=sum(x['scored'] for x in rows),scores_safe_carry=sum(x['scored'] and x['carry_forward'] for x in rows),scores_require_independent_version_replay=sum(x['scored'] and not x['carry_forward'] for x in rows),policy='Carry only entire complete HPO cohort with unchanged native iteration/validation plateau stop before synchronized training cap; repeats require carried HPO cohort and unchanged native stop. All wall-budget stops need independent version replay. Old files never edited.',checked_unix=time.time());(F/'protocol/trainclock_v3_cohort_plan.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','selection_alias_sources']}))
