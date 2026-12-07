import collections,json,re,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];versions=json.loads((F/'configs/current_trial_versions.json').read_text());roster=json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'];rows=[]
for r in roster:
 if r['status']!='REAL_PREDICTION_SCORED':continue
 model=r['model'];d=r['dataset'];suffix=versions.get(model,'')
 for board in ['budget','best']:
  pair=F/'runs'/board/(d+'_'+model);hpo=[];seeds=[];fit_seeds=[];started=[]
  for child in pair.iterdir() if pair.exists() else []:
   match=re.fullmatch(r'(hpo|repeat)_c([012])_s([0-9]+)'+re.escape(suffix),child.name)
   if not match or not child.is_dir():continue
   if any(child.iterdir()):started.append(child.name)
   if match[1]=='hpo' and (child/'fit.json').exists():hpo.append(int(match[2]))
   if match[1]=='repeat' and (child/'fit.json').exists():fit_seeds.append(int(match[3]))
   if match[1]=='repeat' and (child/'score_acceptance.json').exists():seeds.append(int(match[3]))
  selection=F/'configs'/(model+'_'+board+'_'+d+suffix+'_selected.json');rows.append(dict(model=model,dataset=d,board=board,current_suffix=suffix,completed_hpo_candidates=sorted(set(hpo)),missing_hpo_candidates=sorted({0,1,2}-set(hpo)),scored_seeds=sorted(set(seeds)),missing_scored_seeds=sorted({11017,22039,33071}-set(seeds)),completed_unscored_seeds=sorted(set(fit_seeds)-set(seeds)),selection_exists=selection.exists(),current_started_trial_dirs=started,unstarted_current_best_cohort=(board=='best' and not started)))
assert len(rows)==184
models=[]
for model in sorted({x['model'] for x in rows}):
 rs=[x for x in rows if x['model']==model];missing_score=sum(len(x['missing_scored_seeds']) for x in rs);missing_hpo=sum(len(x['missing_hpo_candidates']) for x in rs)
 if missing_score or missing_hpo:models.append(dict(model=model,remaining_scores=missing_score,remaining_hpo=missing_hpo,unstarted_current_best_datasets=[x['dataset'] for x in rs if x['unstarted_current_best_cohort']],completed_unscored=[dict(dataset=x['dataset'],board=x['board'],seeds=x['completed_unscored_seeds']) for x in rs if x['completed_unscored_seeds']]))
r=dict(status='REMAINING_CURRENT_VERSION_WORK_PLAN_NOT_ACCEPTANCE',matrix_board_groups=len(rows),remaining_hpo=sum(len(x['missing_hpo_candidates']) for x in rows),remaining_scores=sum(len(x['missing_scored_seeds']) for x in rows),models=models,rows=rows,scope='Current-version filename/fit/acceptance inventory only, no quality-based placement or new eligibility waiver. Empty current best cohorts are candidates for source/device/resource review; historical other-version data retained. HPO/seed acceptance remains independently audited.',checked_unix=time.time());(F/'results/REMAINING_Current_Work_Plan.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['rows','scope','checked_unix']}))
