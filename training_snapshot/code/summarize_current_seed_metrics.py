"""Provisional current-version per-seed metric/resource summaries; no ranking or final acceptance."""
import csv,json,math,statistics,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];versions=json.loads((F/'configs/current_trial_versions.json').read_text());roster=json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'];metrics=['mean_expression_mse','skill_vs_original','skill_vs_optimized','response_pearson','response_spearman','energy_distance','shared_energy_distance'];seeds=[];summary=[]
def number(x):
 try:
  v=float(x);return v if math.isfinite(v) else None
 except (ValueError,TypeError):return None
for old in roster:
 if old['status']!='REAL_PREDICTION_SCORED':continue
 for board in ['budget','best']:
  root=F/'runs'/board/(old['dataset']+'_'+old['model']);records=[]
  for run in root.glob('repeat*'):
   if versions.get(old['model']) and not run.name.endswith(versions[old['model']]):continue
   if not (run/'score_acceptance.json').exists() or not (run/'fit.json').exists():continue
   fit=json.loads((run/'fit.json').read_text());st=json.loads((run/'status.json').read_text())
   if st.get('status')!='PREDICTION_COMPLETE':continue
   scores=list(csv.DictReader((run/'scores.csv').open()));row=dict(dataset=old['dataset'],model=old['model'],track=old['track'],board=board,seed=fit.get('seed'),candidate=fit.get('candidate'),trial=run.name,current_suffix=versions.get(old['model'],''),score_units=len(scores),fair_final_acceptance=False,path=str(run))
   for metric in metrics:
    vals=[number(r.get(metric)) for r in scores];vals=[v for v in vals if v is not None];row[metric+'_unit_macro_mean']=statistics.mean(vals) if vals else None;row[metric+'_units_present']=len(vals)
   for key in ['training_seconds','validation_seconds','inference_seconds','total_seconds','cpu_process_seconds','peak_rss_kib','peak_npu_allocated_bytes','cold_encoding_charge_seconds','frozen_feature_preparation_charged_seconds']:row[key]=fit.get(key)
   records.append(row);seeds.append(row)
  aggregate=dict(dataset=old['dataset'],model=old['model'],track=old['track'],board=board,scored_seeds=len(records),three_required_seeds_present=len(records)==3 and {r['seed'] for r in records}=={11017,22039,33071},fair_final_acceptance=False)
  for metric in metrics:
   vals=[r[metric+'_unit_macro_mean'] for r in records if r[metric+'_unit_macro_mean'] is not None];aggregate[metric+'_seed_mean']=statistics.mean(vals) if vals else None;aggregate[metric+'_seed_sd']=statistics.stdev(vals) if len(vals)>1 else None;aggregate[metric+'_seeds_present']=len(vals)
  summary.append(aggregate)
def write(name,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r));p=F/'results'/name;tmp=p.with_suffix('.tmp')
 with tmp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
 tmp.replace(p)
write('PROVISIONAL_Current_Per_Seed_Metrics_Resources.csv',seeds);write('PROVISIONAL_Current_Matrix_Board_Seed_Summary.csv',summary)
record=dict(status='PROVISIONAL_DESCRIPTIVE_SUMMARY_NOT_FINAL_RANKING',current_scored_seed_records=len(seeds),matrix_board_groups=len(summary),three_seed_groups=sum(r['three_required_seeds_present'] for r in summary),aggregation='Condition/stage/donor units macro within each seed; sample SD across computational seeds only. Missing metrics remain empty with coverage counts. Legacy and shared Energy separate. No biological CI/p-values or mixed-task SOTA ranking.',current_versions=versions,updated_unix=time.time(),fair_final_acceptance=False);(F/'results/PROVISIONAL_Current_Summary_Metadata.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
