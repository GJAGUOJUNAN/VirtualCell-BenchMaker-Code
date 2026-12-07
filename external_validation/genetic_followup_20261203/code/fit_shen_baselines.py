"""Fixed existing simple-baseline family; choose only on each fold's validation mouse."""
import hashlib,json,resource,time
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT=Path(__file__).resolve().parents[1]
NAMES=['no_change','training_condition_mean','query_anchored_mean_response','ridge_response_alpha10']

def read(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    inventory=json.loads((ROOT/'sources/Panel_Inventory.json').read_text());started=time.time()
    for panel in inventory:
        output=ROOT/f'baselines/Shen2026/fold{panel["fold"]}';output.mkdir(parents=True,exist_ok=True)
        assert not (output/'selection.json').exists(),'Completed baseline selection immutable'
        tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);query=read(panel['roles']['query']['path'])
        targets=panel['targets'];pos={s:i for i,s in enumerate(targets)};mice=sorted(set(tr['mouse']))
        means={(m,s):tr['x'][(tr['mouse']==m)&(tr['label']==s)].mean(0,dtype=np.float64) for m in mice for s in ['control']+targets}
        cm={m:means[m,'control'] for m in mice}
        train_condition=np.array([np.mean([means[m,t] for m in mice],axis=0) for t in targets])
        response=np.array([np.mean([means[m,t]-cm[m] for m in mice],axis=0) for t in targets])
        # Native PerturbNet requires full-gene NB counts; give the fixed ridge the same allowed source RNA.
        cr=Path(panel['native_counts']);full=sparse.load_npz(cr/'train_counts.npz').astype(np.float64)
        full=full.multiply(10000/np.maximum(np.asarray(full.sum(1)).ravel(),1)[:,None]).tocsr();full.data=np.log1p(full.data)
        fullcm={m:np.asarray(full[(tr['mouse']==m)&(tr['label']=='control')].mean(0)).ravel() for m in mice}
        x=[];y=[]
        for m in mice:
            for t in targets:
                identity=np.zeros(len(targets));identity[pos[t]]=1
                x.append(np.r_[fullcm[m],identity]);y.append(means[m,t]-cm[m])
        x=np.array(x);y=np.array(y);dual=np.linalg.solve(x@x.T+10*np.eye(len(x)),y)
        def candidates(controls,fullcontrol):
            anchor=controls.mean(0,dtype=np.float64);design=[]
            for t in targets:
                identity=np.zeros(len(targets));identity[pos[t]]=1;design.append(np.r_[fullcontrol,identity])
            ridge=anchor+np.asarray(design)@x.T@dual
            return np.stack([np.repeat(anchor[None],len(targets),axis=0),train_condition,anchor+response,ridge],axis=1)
        # Validation full genes are read from the same original selected cells, no test treated RNA.
        raw=ROOT/f'panels/Shen2026/fold{panel["fold"]}/val_full_counts.npz'
        if not raw.exists():
            # Reuse the identical frozen cells from a different cache only if it excludes this fold's test mouse.
            source=next(p for p in inventory if panel['val_mice'][0] in p['train_mice'] and panel['test_mice'][0] not in p['train_mice'])
            source_counts=Path(source['native_counts']);identity=read(source_counts/'train_identity.npz')
            own_identity=read(cr/'train_identity.npz');assert np.array_equal(identity['genes'],own_identity['genes'])
            lookup={str(v):i for i,v in enumerate(identity['cell_id'])};positions=np.array([lookup[str(v)] for v in val['cell_id']])
            sparse.save_npz(raw,sparse.load_npz(source_counts/'train_counts.npz')[positions])
        raw_counts=sparse.load_npz(raw).astype(np.float64);raw_counts=raw_counts.multiply(10000/np.maximum(np.asarray(raw_counts.sum(1)).ravel(),1)[:,None]).tocsr();raw_counts.data=np.log1p(raw_counts.data)
        vcontrol=val['label']=='control';vfull=np.asarray(raw_counts[vcontrol].mean(0)).ravel()
        vp=candidates(val['x'][vcontrol],vfull);truth=np.array([val['x'][val['label']==t].mean(0,dtype=np.float64) for t in targets])
        errors=np.mean((vp-truth[:,None])**2,axis=2).mean(0);selected=int(np.argmin(errors))
        qc=sparse.load_npz(cr/'query_counts.npz').astype(np.float64);qc=qc.multiply(10000/np.maximum(np.asarray(qc.sum(1)).ravel(),1)[:,None]).tocsr();qc.data=np.log1p(qc.data)
        predicted=candidates(query['x'],np.asarray(qc.mean(0)).ravel())
        np.savez_compressed(output/'predictions.npz',all_candidates=predicted,selected=predicted[:,selected],labels=np.array(targets),genes=tr['genes'],query_control=query['x'])
        choice=dict(fold=panel['fold'],names=NAMES,selected_candidate=selected,selected_name=NAMES[selected],validation_mse=errors.tolist(),alpha=10,
                    test_expression_loaded=False,source_information='Same selected source cells and allowed native full-gene counts; only outputs use training-selected256genes',
                    panel_sha256={r:panel['roles'][r]['sha256'] for r in ['train','val','query']})
        (output/'selection.json').write_text(json.dumps(choice,indent=2));print(json.dumps(choice),flush=True)
    (ROOT/'sources/baselines_ready.json').write_text(json.dumps(dict(status='VALIDATION_SELECTED_BASELINES_READY',folds=5,
        wall_seconds=time.time()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,test_expression_loaded=False),indent=2))

if __name__=='__main__':main()
