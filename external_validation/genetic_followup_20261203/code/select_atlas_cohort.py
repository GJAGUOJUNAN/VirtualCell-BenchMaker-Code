"""Freeze animals, targets and exact cells from author metadata, before RNA outcomes."""
from datetime import datetime,timezone
import hashlib,json,sys
from pathlib import Path
from inspect_atlas_coverage import ROOT,HTTPFile
sys.path.insert(0,str(ROOT/'runtime/analysis_deps'))
import pandas as pd
import numpy as np
import pyarrow.parquet as pq


def main():
    coverage=pd.read_csv(ROOT/'sources/atlas_animal_target_group_coverage.csv')
    coverage=coverage[coverage.batch=='WB8588_2'].groupby(['source','gene_target'],as_index=False).source_count.sum()
    wide=coverage.pivot(index='source',columns='gene_target',values='source_count').fillna(0)
    animals=set(wide.index[wide.Non_target>=64]);rank=(wide.drop(columns='Non_target')>=32).sum().sort_values(ascending=False,kind='stable').index
    targets=[]
    for target in rank:
        retained=animals.intersection(wide.index[wide[target]>=32])
        if len(retained)>=16 and len(targets)<8:targets.append(target);animals=retained
    assert len(targets)==8 and len(animals)>=16
    animals=sorted(animals,key=lambda m:hashlib.sha256(('Atlas2026|animal|'+m).encode()).hexdigest())[:16]
    roles={m:('train' if i<6 else 'val' if i<8 else 'test') for i,m in enumerate(animals)}
    protocol=dict(status='FROZEN_BEFORE_RNA_EFFECTS_OR_MODEL_FITTING',study='Shi2026',dataset='EVG_Atlas2026_B2',
                  revision='a7c65dc0a64da4bd47cf6ef5f4dec6c7ef745e87',batch='WB8588_2',independent_animals=16,
                  train_animals=[m for m in animals if roles[m]=='train'],validation_animals=[m for m in animals if roles[m]=='val'],
                  test_animals=[m for m in animals if roles[m]=='test'],targets=targets,control='Non_target',
                  target_choice='Coverage-only greedy ranking by number of animals with32QCsingle-guidecells, retain>=16 common animals,8targets; no RNA effects or scores',
                  cell_selection='32cells per animal/condition in SHA256(Atlas2026|cell_id) order, author passes_qc and exactly1guide; both hemisphere samples stay in same animal role',
                  primary_task='Known single-gene response in unseen animals from one Flexpool; sampled mixed brain population, not unseen-gene causal extrapolation or independent-pool replication',
                  genes='256training-only genes; measured target genes retained, remaining genes by training logRNA variance',
                  native_information='Original full integer RNA counts retained for native PerturbNet NB model; all methods and strong baselines allowed same original source cells. Output256genes shared. Model-specific native representations disclosed.',
                  baseline='Existing no-change,training-conditionmean,query-anchoredresponse,ridge_alpha10; validation only, mouse/target equal',
                  configuration='Original frozen30minute candidate; no HPO; seeds11017/22039/33071; faithful native models and recorded costs',
                  output='Each test mouse equal, within mouse each of8targets equal mean-expression MSE; seeds do not increase biological n',
                  source_gate='Match every extracted H5AD observation ID to metadata; never assume global viewer row order. Filter endpoint known partial and not used for final RNA acquisition.',
                  frozen_utc=datetime.now(timezone.utc).isoformat(),model_training_started=False)
    path=ROOT/'protocol/Atlas2026_cohort.json';assert not path.exists();path.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    api=json.loads((ROOT/'sources/atlas_api.json').read_text(encoding='utf-8'))
    tree=json.loads((ROOT/'sources/atlas_metadata_tree.json').read_text(encoding='utf-8'));size=next(x['size'] for x in tree if x['path']=='metadata/all_obs.parquet')
    file=pq.ParquetFile(HTTPFile(f'https://huggingface.co/datasets/perturbai/wholebrain_crispr_atlas/resolve/{api["sha"]}/metadata/all_obs.parquet',size))
    columns=['cell_id','batch','scp_name','source','sex','sample_label','gene_target','num_guides','passes_qc']
    offsets={};selected=[]
    for i in range(file.num_row_groups):
        df=file.read_row_group(i,columns=columns,use_threads=False).to_pandas()
        df['row_in_shard']=df.groupby('scp_name',observed=True).cumcount()+df.scp_name.map(lambda k:offsets.get(k,0)).astype(np.int64)
        for key,num in df.scp_name.value_counts().items():offsets[key]=offsets.get(key,0)+int(num)
        mask=(df.batch=='WB8588_2')&df.source.isin(animals)&df.gene_target.isin(['Non_target']+targets)&df.passes_qc&(df.num_guides==1)
        selected.append(df.loc[mask,['cell_id','scp_name','source','sex','sample_label','gene_target','row_in_shard']].copy())
        print(json.dumps(dict(stage='CELL_METADATA',row_group=i+1,eligible_rows=int(mask.sum()))),flush=True)
    data=pd.concat(selected,ignore_index=True);data['order']=data.cell_id.map(lambda s:hashlib.sha256(('Atlas2026|'+s).encode()).hexdigest())
    picked=data.sort_values('order').groupby(['source','gene_target'],observed=True,sort=False).head(32).copy()
    assert len(picked)==16*9*32 and picked.cell_id.nunique()==len(picked)
    picked['role']=picked.source.map(roles);picked.drop(columns='order').to_csv(ROOT/'protocol/Atlas2026_selected_cells.csv',index=False)
    result=dict(status='EXACT_CELL_COHORT_FROZEN',animals=16,train_animals=6,validation_animals=2,test_animals=8,targets=targets,cells=len(picked),
                technical_shards=sorted(picked.scp_name.unique()),RNA_values_read=False,model_training_started=False,
                selected_cells_sha256=hashlib.sha256((ROOT/'protocol/Atlas2026_selected_cells.csv').read_bytes()).hexdigest())
    (ROOT/'sources/atlas_selected_cohort_receipt.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
