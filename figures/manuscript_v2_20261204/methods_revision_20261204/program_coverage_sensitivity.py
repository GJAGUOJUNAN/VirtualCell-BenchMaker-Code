"""Retrospective threshold sensitivity on saved prediction means; no model inference."""
from pathlib import Path
import json,hashlib,itertools
import numpy as np,pandas as pd
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[2];BIO=REPO/'validation/biological'
def main():
    manifest=json.loads((BIO/'profiles/manifest.json').read_text());sets={}
    for line in (BIO/'resources/hallmark2026.1.gmt').read_text().splitlines():
        name,_,*genes=line.split('\t');sets[name]=set(genes)
    references={};masks={};coverage=[]
    for row in manifest['panels']:
        p=BIO/'profiles'/row['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
        with np.load(p,allow_pickle=False) as z:r=dict(z)
        key=(row['dataset'],row['board']);references[key]=r;symbols=r['symbols'].tolist();unique={s:i for i,s in enumerate(symbols) if s and symbols.count(s)==1};masks[key]={}
        for name,genes in sorted(sets.items()):
            ids=np.array([unique[s] for s in sorted(set(unique)&genes)],dtype=int)
            for minimum,frac in itertools.product([5,10,20],[.05,.1,.2]):
                eligible=key[0]!='D015' and len(ids)>=minimum and len(ids)/len(genes)>=frac
                coverage.append(dict(dataset=key[0],board=key[1],program=name,min_genes=minimum,min_fraction=frac,measured_genes=len(ids),full_set_genes=len(genes),eligible=eligible))
                if eligible:masks[key].setdefault((minimum,frac),{})[name]=ids
    rows=[]
    for item in manifest['predictions']:
        p=BIO/'profiles'/item['file'];assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']
        with np.load(p,allow_pickle=False) as z:means=z['means']
        key=item['dataset'],item['board'];r=references[key];truth=r['truth']-r['control'];pred=means-r['control'];base=r['baseline']-r['control']
        for minimum,frac in itertools.product([5,10,20],[.05,.1,.2]):
            mm=[];bb=[]
            for ids in masks[key].get((minimum,frac),{}).values():
                t=(truth[:,ids]/r['scale'][ids]).mean(1);m=(pred[:,ids]/r['scale'][ids]).mean(1);b=(base[:,ids]/r['scale'][ids]).mean(1)
                mm.append(float(np.mean((m-t)**2)));bb.append(float(np.mean((b-t)**2)))
            ratio=np.mean(mm)/np.mean(bb) if bb and np.mean(bb)>0 else np.nan
            rows.append(dict(dataset=key[0],board=key[1],model=item['model'],seed=item['seed'],min_genes=minimum,min_fraction=frac,programs=len(mm),program_ratio=ratio))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'program_coverage_sensitivity_seed.csv',index=False,encoding='utf-8-sig');pd.DataFrame(coverage).to_csv(OUT/'program_coverage_grid.csv',index=False,encoding='utf-8-sig')
    decisions=[]
    for key,r in frame.groupby(['dataset','board','model','min_genes','min_fraction']):
        valid=len(r)==3 and r.program_ratio.notna().all();decisions.append(dict(zip(['dataset','board','model','min_genes','min_fraction'],key),programs=int(r.programs.iloc[0]),mean_ratio=r.program_ratio.mean() if valid else np.nan,all_seed_improve=bool(valid and r.program_ratio.lt(1).all()),scorable=valid))
    dec=pd.DataFrame(decisions);dec.to_csv(OUT/'program_coverage_sensitivity_cases.csv',index=False,encoding='utf-8-sig')
    summary=dec.groupby(['min_genes','min_fraction']).agg(comparisons=('model','size'),scorable=('scorable','sum'),all_seed_improve=('all_seed_improve','sum')).reset_index();summary.to_csv(OUT/'program_coverage_sensitivity_summary.csv',index=False,encoding='utf-8-sig')
    primary=dec[(dec.min_genes==10)&(dec.min_fraction==.1)].merge(pd.read_csv(OUT.parent/'source_data/fig7_all_program_seed_means.csv'),on=['dataset','board','model'])
    assert np.allclose(primary.mean_ratio,primary.program_ratio,equal_nan=True,rtol=1e-10,atol=1e-12)
    original=pd.read_csv(BIO/'results/endpoint_decisions.csv');counts=[]
    for f,r in original.groupby('fraction'):
        counts.append(dict(response_fraction=f,comparisons=len(r),mse_wins=int(r.overall_mse_better_all_seeds.sum()),joint_wins=int(r.gene_joint_decision.eq('PASS').sum()),overlap=int((r.overall_mse_better_all_seeds&r.gene_joint_decision.eq('PASS')).sum())))
    pd.DataFrame(counts).to_csv(OUT/'response_fraction_sensitivity.csv',index=False,encoding='utf-8-sig')
    print(summary.to_string(index=False));print('Original primary program ratios reproduced; all predictions unchanged.')
if __name__=='__main__':main()
