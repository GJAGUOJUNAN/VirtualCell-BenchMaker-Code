"""Read-only recomputation from sealed per-unit scores; no model fitting or tuning."""
from pathlib import Path
import ast,csv,gzip,hashlib,importlib.util,itertools,json,math,statistics,collections,os
R=Path(os.environ.get('VCB_REPO_ROOT',str(Path(__file__).resolve().parents[2])));O=Path(__file__).parent/'results';O.mkdir(exist_ok=True)
S=(11017,22039,33071)
spec=importlib.util.spec_from_file_location('sealed_analysis',(Path(__file__).parent/'analyze_cross_dataset_advantage.py'));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
def readcsv(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def write(name,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for row in rows for k in row))
 with (O/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows([{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()} for row in rows])
def task(dataset,model):
 if dataset in ['D029','D045']:return 'G1'
 if dataset=='D036':return 'G2'
 if dataset in ['D055','D060']:return 'G3' if model in ['CellOracle','RegVelo'] else 'G4'
 if dataset=='D007':return 'C2'
 if dataset in ['D012','D015','D048','D054']:return 'C1'
 if dataset=='D027':return 'T1'
 if dataset in ['D008','D046','D059','D065']:return 'T2'
 raise ValueError(f'Unmapped task: {dataset}, {model}')
LEVEL={'D029':'technical_group','D045':'technical_group','D036':'combination','D007':'combination','D012':'patient_source','D015':'mouse_source_label','D048':'plate','D054':'cell_line','D008':'future_stage','D027':'interpolation','D046':'future_stage','D059':'future_stage','D065':'donor_and_future_stage','D055':'KO_library','D060':'pooled_cell_holdout'}
META=json.loads((R/'analysis_metadata.json').read_text('utf-8'))
INFO={x['model']:tuple(x[k] for k in ['fitting_expression','query_information','external_features_or_priors','validation_target_access']) for x in META['current']['T13A']}
def boundary(a,b,d):
 # These are documented access categories, not proof of identical inputs or information quantity.
 return {'training_KO_asymmetry':d in ['D055','D060'] and ((a in ['CellOracle','RegVelo'])!=(b in ['CellOracle','RegVelo'])), 'documented_access_categories_differ':INFO[a]!=INFO[b]}
snapshot=R/'data/score_snapshot.json.gz'
with gzip.open(snapshot,'rt',encoding='utf-8') as f:raw=json.load(f)
groups={(tr,b,d):{m:{int(seed):scores for seed,scores in vals.items()} for m,vals in models.items()} for tr,b,d,models in raw['groups']}
assert sum(len(v) for ms in groups.values() for v in ms.values())==546
model_rows,pair_rows=mod.analyze(groups)
assert len(model_rows)==182
old=readcsv(R/'output/model_gains.csv');lookup={(x['model'],x['dataset'],x['board']):x for x in old}
maxdiff=0.
for row in model_rows:
 saved=lookup[row['model'],row['dataset'],row['board']]
 for field in ['seed_gain_original_pp','seed_gain_optimized_pp']:
  delta=max(abs(a-b) for a,b in zip(row[field],ast.literal_eval(saved[field])));maxdiff=max(maxdiff,delta)
  assert delta<1e-8,(row['model'],row['dataset'],field,delta)
 row.update(subtask=task(row['dataset'],row['model']),holdout_level=LEVEL[row['dataset']])
write('01_model_dataset_budget_gains.csv',model_rows)
for b,expected in [('best',(27,13,90)),('budget',(27,12,92))]:
 rows=[x for x in model_rows if x['board']==b]
 result=(sum(min(x['seed_gain_original_pp'])>0 for x in rows),sum(min(x['seed_gain_optimized_pp'])>0 for x in rows),len(rows));assert result==expected,result
advantages=[]
for t,b,base,threshold in itertools.product(['G1','G2','G3','G4','C1','C2','T1','T2'],['best','budget'],['original','optimized'],[0,1,5]):
 rows=[x for x in model_rows if x['subtask']==t and x['board']==b];field='seed_gain_'+base+'_pp'
 advantages.append(dict(subtask=t,board=b,baseline=base,threshold_pct=threshold,scored_groups=len(rows),all_seed_advantages=sum(min(x[field])>threshold for x in rows),all_seed_worse=sum(max(x[field]) < -threshold for x in rows),datasets=sorted({x['dataset'] for x in rows})))
write('02_advantages_by_8_tasks.csv',advantages)
reversals=[];contrast_rows=[];sensitivity=[]
for threshold in [0.,1.,5.]:
 counts,rev=mod.compare_datasets(pair_rows,threshold)
 assert len(rev)=={0.:86,1.:84,5.:73}[threshold],counts
 for row in rev:
  a,b,da,db=row['model_a'],row['model_b'],row['dataset_a'],row['dataset_b']
  ta1,tb1,ta2,tb2=task(da,a),task(da,b),task(db,a),task(db,b)
  change=(ta1!=ta2 or tb1!=tb2)
  category='different_subtasks' if change else 'cross_information_task_pair' if ta1!=tb1 else 'same_single_subtask'
  row.update(threshold_pp=threshold,task_a_dataset_a=ta1,task_b_dataset_a=tb1,task_a_dataset_b=ta2,task_b_dataset_b=tb2,task_category=category,holdout_a=LEVEL[da],holdout_b=LEVEL[db],same_holdout_level=LEVEL[da]==LEVEL[db],same_budget=True,**boundary(a,b,da))
  row['documented_access_category_change_between_datasets']='not_assessed';row['dataset_specific_information_equality_verified']=False
  row['input_gene_or_prior_coverage_change']='possible_expanded_CellOracle_input' if 'CellOracle' in [a,b] and {da,db}=={'D055','D060'} else 'not_independently_equalized'
  reversals.append(row)
 for category in ['same_single_subtask','different_subtasks','cross_information_task_pair']:
  part=[x for x in rev if x['task_category']==category]
  sensitivity.append(dict(threshold_pp=threshold,task_category=category,reversal_records=len(part),same_holdout_records=sum(x['same_holdout_level'] for x in part),info_category_asymmetric_records=sum(x['documented_access_categories_differ'] for x in part),training_KO_asymmetric_records=sum(x['training_KO_asymmetry'] for x in part)))
write('03_cross_dataset_reversals_annotated.csv',reversals)
write('04_reversal_decomposition.csv',sensitivity)
# Reconcile every original 1pp record identity and cross-seed interval, not just the total.
origrev=readcsv(R/'output/reversals.csv');newrev=[x for x in reversals if x['threshold_pp']==1.]
key=lambda x:(x['track'],x['board'],x['model_a'],x['model_b'],*sorted([x['dataset_a'],x['dataset_b']]))
assert {key(x) for x in origrev}=={key(x) for x in newrev}
for x in origrev:
 y=next(z for z in newrev if key(x)==key(z))
 for dcol,rcol in [('dataset_a','range_a_pp'),('dataset_b','range_b_pp')]:
  rr=y['range_a_pp'] if y['dataset_a']==x[dcol] else y['range_b_pp'];assert max(abs(a-b) for a,b in zip(ast.literal_eval(x[rcol]),rr))<1e-8
# Enumerate all eligible cross-dataset contrasts so subgroup counts have denominators.
pairgroups=collections.defaultdict(list)
for row in pair_rows:
 if 'excluded' not in row:pairgroups[(row['track'],row['board'],row['model_a'],row['model_b'])].append(row)
for key_,rows in pairgroups.items():
 for x,y in itertools.combinations(rows,2):
  a,b=key_[2:];da,db=x['dataset'],y['dataset'];ta,tb,ua,ub=task(da,a),task(da,b),task(db,a),task(db,b)
  cat='different_subtasks' if (ta!=ua or tb!=ub) else 'cross_information_task_pair' if ta!=tb else 'same_single_subtask'
  contrast_rows.append(dict(track=key_[0],board=key_[1],model_a=a,model_b=b,dataset_a=da,dataset_b=db,task_category=cat,subtask=ta if ta==tb==ua==ub else f'{ta}/{tb} vs {ua}/{ub}',same_holdout_level=LEVEL[da]==LEVEL[db],direction_a=mod.direction(x['across_seed_gap_pp'],1),direction_b=mod.direction(y['across_seed_gap_pp'],1),reversal=mod.direction(x['across_seed_gap_pp'],1)*mod.direction(y['across_seed_gap_pp'],1)==-1,**boundary(a,b,da)))
write('05_all_cross_dataset_contrasts.csv',contrast_rows)
contrast_summary=[]
for cat in ['same_single_subtask','different_subtasks','cross_information_task_pair']:
 part=[x for x in contrast_rows if x['task_category']==cat]
 for holdout in [False,True]:
  rows=[x for x in part if not holdout or x['same_holdout_level']]
  contrast_summary.append(dict(task_category=cat,require_same_holdout=holdout,eligible_contrasts=len(rows),resolved_contrasts=sum(x['direction_a']*x['direction_b']!=0 for x in rows),reversals=sum(x['reversal'] for x in rows)))
write('06_reversals_with_denominators.csv',contrast_summary)
# Budget changes are separate from the original 84, whose records hold budget fixed.
budget_records=[]
for (tr,d),modelset in {(tr,d):set(groups.get((tr,'best',d),{}))&set(groups.get((tr,'budget',d),{})) for tr,_,d in groups}.items():
 for a,b in itertools.combinations(sorted(modelset),2):
  left,right=groups[tr,'best',d],groups[tr,'budget',d]
  try:units=mod.common_units([*[left[m][s] for m in [a,b] for s in S],*[right[m][s] for m in [a,b] for s in S]])
  except ValueError:continue
  ints=[]
  for vals in [left,right]:
   base=mod.macro(vals[a][S[0]],units,2);aa=mod.gains(vals[a],units,base);bb=mod.gains(vals[b],units,base);ints.append([min(aa)-max(bb),max(aa)-min(bb)])
  for t in [0.,1.,5.]:budget_records.append(dict(dataset=d,model_a=a,model_b=b,task_a=task(d,a),task_b=task(d,b),threshold_pp=t,shared_units=len(units),range_12h=ints[0],range_30min=ints[1],direction_12h=mod.direction(ints[0],t),direction_30min=mod.direction(ints[1],t),budget_rank_reversal=mod.direction(ints[0],t)*mod.direction(ints[1],t)==-1,**boundary(a,b,d)))
write('07_budget_rank_changes_separate.csv',budget_records)
# Paired advantage classification on the intersection of units across budgets for the same model.
budget_adv=[]
for tr,_,d in groups:
 if _!='best':continue
 for m in set(groups[tr,'best',d])&set(groups[tr,'budget',d]):
  L,V=groups[tr,'best',d][m],groups[tr,'budget',d][m];units=mod.common_units([*L.values(),*V.values()]);den=mod.macro(L[S[0]],units,2);lg,vg=mod.gains(L,units,den),mod.gains(V,units,den)
  budget_adv.append(dict(dataset=d,model=m,subtask=task(d,m),shared_units=len(units),advantage_12h=min(lg)>0,advantage_30min=min(vg)>0,changed=(min(lg)>0)!=(min(vg)>0)))
assert len(budget_adv)==90
write('08_budget_advantage_changes.csv',budget_adv)
# Audit selection using validation only; do not retune on final test outcomes.
selection=readcsv(R/'figures/manuscript_v2_20261204/methods_revision_20261204/round3/server_full_methods_20261205/model_selection_checks_182.csv');selrows=[]
for x in selection:
 receipt=json.loads(x['complete_receipt_json']);vals=receipt.get('validation_results',[]);valid=[]
 for v in vals:
  if isinstance(v,list) and len(v)>=2 and isinstance(v[0],(int,float)) and math.isfinite(v[0]):valid.append((float(v[0]),int(v[1])))
 selected=int(x['candidate']);no=x['no_independent_validation']=='True'
 choice=min(valid,key=lambda t:(t[0],t[1]))[1] if valid else None
 losses={k:v for v,k in valid};best=losses.get(selected);default=losses.get(0)
 selrows.append(dict(model=x['model'],dataset=x['dataset'],board=x['board'],subtask=task(x['dataset'],x['model']),selected_candidate=selected,no_independent_validation=no,finite_candidate_count=len(valid),selection_reproduces=(choice==selected) if not no else selected==0,selected_search_edge=(selected!=0) if not no else None,edge_side='lower' if selected==1 else 'upper' if selected==2 else 'central_or_no_validation',best_validation_mse=best,default_validation_mse=default,improvement_over_default_pct=(100*(1-best/default)) if best is not None and default and default>0 else None,validation_results=vals,test_used=x['test_used_flag']))
assert len(selrows)==182 and all(x['selection_reproduces'] for x in selrows) and all(x['test_used']=='False' for x in selrows)
write('09_validation_selection_audit.csv',selrows)
permodel=[]
for m in sorted({x['model'] for x in selrows}):
 rows=[x for x in selrows if x['model']==m];val=[x for x in rows if not x['no_independent_validation']]
 permodel.append(dict(model=m,groups=len(rows),validation_selected=len(val),no_validation_default=len(rows)-len(val),lower_edge=sum(x['selected_candidate']==1 for x in val),upper_edge=sum(x['selected_candidate']==2 for x in val),central=sum(x['selected_candidate']==0 for x in val),selection_mismatch=sum(not x['selection_reproduces'] for x in rows),all_three_finite=sum(x['finite_candidate_count']==3 for x in val)))
write('10_selection_summary_by_model.csv',permodel)
summary={'source_scored_repeats':546,'recomputed_model_dataset_budget_groups':182,'maximum_saved_gain_difference_pp':maxdiff,'reversal_1pp_total':len(newrev),'reversal_1pp_categories':dict(collections.Counter(x['task_category'] for x in newrev)),'reversal_1pp_by_budget':dict(collections.Counter(x['board'] for x in newrev)),'reversal_1pp_same_holdout':sum(x['same_holdout_level'] for x in newrev),'reversal_1pp_info_asymmetric':sum(x['documented_access_categories_differ'] for x in newrev),'original_84_cross_budget_records':0,'budget_reversals_1pp':sum(x['budget_rank_reversal'] for x in budget_records if x['threshold_pp']==1),'budget_pair_opportunities_1pp':sum(x['threshold_pp']==1 for x in budget_records),'budget_advantage_classification_changes':sum(x['changed'] for x in budget_adv),'validation_groups':sum(not x['no_independent_validation'] for x in selrows),'no_validation_groups':sum(x['no_independent_validation'] for x in selrows),'selected_noncentral_groups':sum(x['selected_search_edge'] is True for x in selrows),'selection_mismatches':0,'input_sha256':{(str(p.relative_to(R)) if p.is_relative_to(R) else p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in [snapshot,R/'output/model_gains.csv',R/'output/reversals.csv',(Path(__file__).parent/'analyze_cross_dataset_advantage.py')]}}
(O/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),'utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
print('SUBTASK ADVANTAGES',json.dumps([x for x in advantages if x['baseline']=='optimized' and x['threshold_pct']==0],ensure_ascii=False))
