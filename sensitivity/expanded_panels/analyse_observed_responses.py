"""Post hoc observed-response diagnostics, using original biological-unit identities."""
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='2'
import csv,hashlib,json
import numpy as np
from scipy.stats import spearmanr
OUT=Path('sensitivity/expanded_panels/response_diagnostics')
E=Path('external_inputs/virtual_cell_external_validation_20261203')
A=Path('external_inputs/virtual_cell_genetic_followup_20261203')
I=Path('external_inputs/virtual_cell_independent_validation_20261202')
hashes={};rows=[];vectors={};gene_axes={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
 hashes[str(p)]=sha(p)
 with np.load(p) as z:return dict(z)
def csvread(p):
 hashes[str(p)]=sha(p)
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,records):
 if not records:return
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def corr(a,b):
 return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None
def common_gene_set(panels):
 common=set(panels[0]['test']['genes'])
 for p in panels:common.intersection_update(p['test']['genes'])
 return np.array([g for g in panels[0]['test']['genes'] if g in common])
def add(study,unit,condition,pool,reference_unit,t,q,genes,fold,full_panel_no_change_mse=None):
 delta=t.mean(0,dtype=np.float64)-q.mean(0,dtype=np.float64)
 rms=float(np.sqrt(np.mean(delta**2)));noise=float(np.sqrt(np.mean(q.var(0,ddof=1)))) if len(q)>1 else None
 key=(study,str(unit),str(condition));assert key not in vectors
 vectors[key]=delta;gene_axes[study]=genes
 if full_panel_no_change_mse is None:full_panel_no_change_mse=float(np.mean(delta**2))
 rows.append(dict(study=study,unit=str(unit),condition=str(condition),biological_cluster=str(pool),reference_unit=str(reference_unit),fold=fold,genes=len(genes),target_cells=len(t),reference_cells=len(q),observed_response_rms=rms,reference_within_unit_rms_sd=noise,control_standardized_rms=rms/noise if noise and noise>0 else None,full_256_no_change_mse=full_panel_no_change_mse,leave_one_unit_out_correlation=None))
def project(data,genes):
 pos={g:i for i,g in enumerate(data['genes'])};return data['x'][:,[pos[g] for g in genes]]

def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 # Match each treated animal to the original test-fold vehicle. Different
 # replicate contrasts within a dose use disjoint treated and vehicle animals.
 panels=[{r:load(E/'panels/TCDD2022'/f'fold{k}'/(r+'.npz')) for r in ['test','query']} for k in range(3)]
 genes=common_gene_set(panels)
 for fold,p in enumerate(panels):
  t,q=p['test'],p['query'];tx,qx=project(t,genes),project(q,genes);ref,=np.unique(q['group'])
  for unit in np.unique(t['group']):
   mask=t['group']==unit;condition,=np.unique(t['label'][mask]);nc=float(np.mean((t['x'][mask].mean(0,dtype=np.float64)-q['x'].mean(0,dtype=np.float64))**2));add('TCDD',unit,condition,'vehicle_'+str(ref),ref,tx[mask],qx,genes,fold,nc)
 # Day52-minus-day11 within each held-out donor; pool dependence is retained.
 t=load(E/'panels/Jerber2021/test.npz');q=load(E/'panels/Jerber2021/query.npz');genes=t['genes'];assert np.array_equal(genes,q['genes'])
 for unit in np.unique(t['group']):
  tm=t['group']==unit;qm=q['group']==unit;pool,=np.unique(t['batch'][tm]);add('Jerber',unit,'day52',pool,unit,t['x'][tm],q['x'][qm],genes,0)
 # Target-minus-non-targeting RNA within each test mouse, in the same Flexpool.
 t=load(A/'panels/Atlas2026/test.npz');q=load(A/'panels/Atlas2026/query.npz');genes=t['genes'];assert np.array_equal(genes,q['genes'])
 for unit in np.unique(t['group']):
  for target in np.unique(t['label']):
   tm=(t['group']==unit)&(t['label']==target);qm=q['group']==unit;add('Atlas',unit,target,'single_Flexpool',unit,t['x'][tm],q['x'][qm],genes,0)
 # LMQ-minus-control within donor and author-defined cell type; all rotating
 # folds contribute once and are projected onto their common measured genes.
 panels=[{r:load(I/'panels'/f'fold{k}'/(r+'.npz')) for r in ['test','query']} for k in range(3)];genes=common_gene_set(panels)
 for fold,p in enumerate(panels):
  t,q=p['test'],p['query'];tx,qx=project(t,genes),project(q,genes)
  for unit in np.unique(t['donor']):
   for kind in np.unique(t['celltype']):
    tm=(t['donor']==unit)&(t['celltype']==kind);qm=(q['donor']==unit)&(q['celltype']==kind)
    if tm.any() and qm.any():
     nc=float(np.mean((t['x'][tm].mean(0,dtype=np.float64)-q['x'][qm].mean(0,dtype=np.float64))**2));add('Fergusson',unit,kind,unit,unit,tx[tm],qx[qm],genes,fold,nc)

def reproducibility():
 groups=defaultdict(list);pairs=[];summaries=[]
 for row in rows:groups[row['study'],row['condition']].append(row)
 for (study,condition),group in groups.items():
  for a,b in combinations(group,2):
   pairs.append(dict(study=study,condition=condition,unit_a=a['unit'],unit_b=b['unit'],genes=a['genes'],same_cluster=a['biological_cluster']==b['biological_cluster'],response_correlation=corr(vectors[study,a['unit'],condition],vectors[study,b['unit'],condition])))
  for row in group:
   others=[vectors[study,x['unit'],condition] for x in group if x is not row]
   row['leave_one_unit_out_correlation']=corr(vectors[study,row['unit'],condition],np.mean(others,axis=0)) if others else None
 for study in ['TCDD','Jerber','Atlas','Fergusson']:
  group=[r for r in rows if r['study']==study];ps=[r for r in pairs if r['study']==study and r['response_correlation'] is not None]
  summaries.append(dict(study=study,biological_units=len(set(r['unit'] for r in group)),conditions=len(set(r['condition'] for r in group)),unit_condition_records=len(group),common_measured_genes=group[0]['genes'],median_response_rms=float(np.median([r['observed_response_rms'] for r in group])),median_control_standardized_rms=float(np.median([r['control_standardized_rms'] for r in group if r['control_standardized_rms'] is not None])),pairwise_records=len(ps),median_pairwise_response_correlation=float(np.median([r['response_correlation'] for r in ps])),minimum_pairwise_response_correlation=min(r['response_correlation'] for r in ps),maximum_pairwise_response_correlation=max(r['response_correlation'] for r in ps),median_leave_one_unit_out_correlation=float(np.median([r['leave_one_unit_out_correlation'] for r in group if r['leave_one_unit_out_correlation'] is not None]))))
 write('response_unit_features.csv',rows);write('replicate_pair_correlations.csv',pairs);write('study_descriptive_summary.csv',summaries)
 for study,genes in gene_axes.items():
  keys=[k for k in vectors if k[0]==study]
  np.savez_compressed(OUT/(study+'_response_vectors.npz'),genes=genes,units=np.array([k[1] for k in keys]),conditions=np.array([k[2] for k in keys]),delta=np.stack([vectors[k] for k in keys]))
 return summaries

def link_gains():
 raw=[]
 def accept(study,model,unit,condition,seed,mm,bm):raw.append(dict(study=study,model=model,unit=str(unit),condition=str(condition),seed=int(seed),model_mse=float(mm),baseline_mse=float(bm)))
 for p in (E/'results').glob('tcdd_*/mouse_scores.csv'):
  for r in csvread(p):accept('TCDD',r['model'],r['mouse'],r['condition'],r['seed'],r['model_mse'],r['baseline_mse'])
 for r in csvread(E/'results/temporal/donor_scores.csv'):accept('Jerber',r['model'],r['donor'],'day52',r['seed'],r['model_mse'],r['baseline_mse'])
 for r in csvread(A/'results/unit_scores.csv'):
  if r['scope']=='all_targets':accept('Atlas',r['model'],r['mouse'],r['target'],r['seed'],r['model_mse'],r['baseline_mse'])
 for r in csvread(I/'results/unit_scores.csv'):accept('Fergusson','CMonge',r['donor'],r['celltype'],r['seed'],r['model_mse'],r['baseline_mse'])
 for r in csvread(E/'results/fergusson_crisp/celltype_scores.csv'):accept('Fergusson','CRISP',r['donor'],r['celltype'],r['seed'],r['model_mse'],r['baseline_mse'])
 grouped=defaultdict(list);features={(r['study'],r['unit'],r['condition']):r for r in rows};linked=[]
 for r in raw:grouped[r['study'],r['model'],r['unit'],r['condition']].append(r)
 for (study,model,unit,condition),rs in grouped.items():
  assert sorted(r['seed'] for r in rs)==[11017,22039,33071]
  f=features[study,unit,condition];mm=float(np.mean([r['model_mse'] for r in rs]));bm=float(np.mean([r['baseline_mse'] for r in rs]));assert bm>0
  nc=f['full_256_no_change_mse'];linked.append(dict(study=study,model=model,unit=unit,condition=condition,model_mse=mm,baseline_mse=bm,gain_percent=100*(1-mm/bm),absolute_mse_reduction=bm-mm,observed_response_rms=f['observed_response_rms'],control_standardized_rms=f['control_standardized_rms'],leave_one_unit_out_correlation=f['leave_one_unit_out_correlation'],diagnostic_genes=f['genes'],gain_gene_scope='original frozen 256-gene score',full_256_no_change_mse=nc,baseline_to_no_change_mse=bm/nc if nc>0 else None,baseline_reduction_from_no_change_percent=100*(1-bm/nc) if nc>0 else None,biological_cluster=f['biological_cluster']))
 write('response_features_linked_to_frozen_gains.csv',linked);associations=[]
 for study,model in sorted(set((r['study'],r['model']) for r in linked)):
  rs=[r for r in linked if (r['study'],r['model'])==(study,model)]
  for feature in ['observed_response_rms','control_standardized_rms','leave_one_unit_out_correlation']:
   for endpoint in ['gain_percent','absolute_mse_reduction','baseline_mse']:
    finite=[r for r in rs if r[feature] is not None and np.isfinite(r[feature]) and np.isfinite(r[endpoint])]
    x=[r[feature] for r in finite];y=[r[endpoint] for r in finite]
    rho=float(spearmanr(x,y).statistic) if len(finite)>=3 and np.std(x)>0 and np.std(y)>0 else None
    associations.append(dict(study=study,model=model,feature=feature,endpoint=endpoint,unit_condition_records=len(finite),biological_units=len(set(r['unit'] for r in finite)),spearman_rho=rho,inference='descriptive dependent comparisons; no P value'))
 write('within_study_model_associations.csv',associations)
 return len(linked),len(associations)

def dose_diagnostics():
 conditions=sorted(set(k[2] for k in vectors if k[0]=='TCDD'),key=lambda s:float(s.split('_')[1]));dose=np.array([float(s.split('_')[1]) for s in conditions]);mean=np.stack([np.mean([v for k,v in vectors.items() if k[0]=='TCDD' and k[2]==c],axis=0) for c in conditions])
 profiles=[]
 for i,g in enumerate(gene_axes['TCDD']):
  rho=float(spearmanr(np.log10(dose),mean[:,i]).statistic);profiles.append(dict(gene=g,spearman_logdose_signed_change=rho,absolute_rho=abs(rho)))
 write('TCDD_gene_dose_rank_correlations.csv',profiles)
 records=[]
 for i,c in enumerate(conditions):
  rs=[r for r in rows if r['study']=='TCDD' and r['condition']==c];records.append(dict(condition=c,dose_mg_kg=float(dose[i]),treated_mice=len(rs),mean_response_profile_rms=float(np.sqrt(np.mean(mean[i]**2))),median_unit_standardized_rms=float(np.median([r['control_standardized_rms'] for r in rs]))))
 write('TCDD_dose_response_summary.csv',records)
 return dict(dose_levels=len(dose),common_genes=len(profiles),fraction_genes_absolute_spearman_at_least_09=float(np.mean([r['absolute_rho']>=.9 for r in profiles])),median_absolute_gene_spearman=float(np.median([r['absolute_rho'] for r in profiles])),spearman_logdose_mean_profile_rms=float(spearmanr(np.log10(dose),[r['mean_response_profile_rms'] for r in records]).statistic))

if __name__=='__main__':
 prepare();summaries=reproducibility();n,a=link_gains();dose=dose_diagnostics()
 summary=dict(studies=summaries,linked_unit_model_records=n,descriptive_associations=a,tcdd_dose_diagnostics=dose,limitations=['post hoc observational diagnostics','gene spaces differ between studies; rotating-fold studies use the intersection of their existing 256-gene panels','cross-study raw RMS is not a common-unit effect measure','control-standardized RMS divides change RMS by within-reference-cell RMS SD; this is not an independently estimated biological signal-to-noise ratio','original MSE gains remain on their frozen 256-gene axes','shared controls, donors, conditions, pools and models create dependence','three computational seeds are averaged before unit associations','no pooled significance test or causal claim about learnability'])
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));(OUT/'input_sha256.json').write_text(json.dumps(hashes,indent=2));print(json.dumps(summary))
