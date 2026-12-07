"""Validation-selected fixed strong baselines; exact mouse/condition hierarchy, no test truth."""
import hashlib,json,time,resource
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT=Path(__file__).resolve().parents[1]
NAMES=['no_change','training_condition_mean','query_anchored_mean_response','ridge_response_alpha10']
def read(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)
def full_normalized(path):
    x=sparse.load_npz(path).astype(np.float64);x=x.multiply(10000/np.maximum(np.asarray(x.sum(1)).ravel(),1)[:,None]).tocsr();x.data=np.log1p(x.data);return x

def main():
    started=time.time();panel=json.loads((ROOT/'sources/Panel_Inventory.json').read_text())[0]
    tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);q=read(panel['roles']['query']['path']);targets=panel['targets']
    mice=panel['train_mice'];cr=Path(panel['native_counts']);train_full=full_normalized(cr/'train_counts.npz');val_full=full_normalized(cr/'val_counts.npz');query_full=full_normalized(cr/'query_counts.npz')
    means={(m,s):tr['x'][(tr['mouse']==m)&(tr['label']==s)].mean(0,dtype=np.float64) for m in mice for s in ['control']+targets}
    controls={m:means[m,'control'] for m in mice};trainmean=np.array([np.mean([means[m,t] for m in mice],axis=0) for t in targets]);response=np.array([np.mean([means[m,t]-controls[m] for m in mice],axis=0) for t in targets])
    x=[];y=[]
    for m in mice:
        anchor=np.asarray(train_full[(tr['mouse']==m)&(tr['label']=='control')].mean(0)).ravel()
        for i,t in enumerate(targets):identity=np.eye(len(targets))[i];x.append(np.r_[anchor,identity]);y.append(means[m,t]-controls[m])
    x=np.array(x);y=np.array(y);dual=np.linalg.solve(x@x.T+10*np.eye(len(x)),y)
    def candidates(data,full,mouse):
        mask=(data['mouse']==mouse)&(data['label']=='control');anchor=data['x'][mask].mean(0,dtype=np.float64);f=np.asarray(full[mask].mean(0)).ravel()
        query=np.array([np.r_[f,np.eye(len(targets))[i]] for i in range(len(targets))]);ridge=anchor+query@x.T@dual
        return np.stack([np.repeat(anchor[None],len(targets),axis=0),trainmean,anchor+response,ridge],axis=1)
    validation=[]
    for m in panel['val_mice']:
        p=candidates(val,val_full,m);truth=np.array([val['x'][(val['mouse']==m)&(val['label']==t)].mean(0,dtype=np.float64) for t in targets]);validation.append(np.mean((p-truth[:,None])**2,axis=2))
    validation=np.array(validation)
    TFs=[g for g in targets if g in ['Maf','Lhx3','Myod1','Pou3f3','Srf','Olig2']]
    scopes={'all_targets':targets,'TF_targets':TFs};out=ROOT/'baselines/Atlas2026';out.mkdir(parents=True,exist_ok=True);assert not (out/'selection.json').exists()
    choices={}
    for name,scope in scopes.items():
        indices=[targets.index(t) for t in scope];errors=validation[:,indices,:].mean(axis=(0,1));selected=int(np.argmin(errors))
        choices[name]=dict(targets=scope,names=NAMES,selected_candidate=selected,selected_name=NAMES[selected],validation_mse=errors.tolist(),test_expression_loaded=False,alpha=10)
    (out/'selection.json').write_text(json.dumps(choices,indent=2));all_predictions=np.array([candidates(q,query_full,m) for m in panel['test_mice']])
    np.savez_compressed(out/'predictions.npz',all_candidates=all_predictions,animals=np.array(panel['test_mice']),labels=np.array(targets),genes=tr['genes'],query_control=q['x'])
    record=dict(status='FROZEN_ATLAS_BASELINES_READY',scopes=choices,wall_seconds=time.time()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                training_full_source_gene_count=train_full.shape[1],output_genes=256,test_expression_loaded=False)
    (ROOT/'sources/atlas_baselines_ready.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)

if __name__=='__main__':main()
