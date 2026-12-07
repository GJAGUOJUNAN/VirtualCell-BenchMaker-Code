"""Same four strong baseline formulas; choose on held-out validation units only."""
import json
import resource
import time
import numpy as np
from common import ROOT,REMOTE,read,write,sha

NAMES=['no_change','training_condition_mean','query_anchored_mean_response','ridge_response_alpha10']

def load_role(panel,role,full=False):
    path=panel['roles'][role]['path']
    if full:path=path[:-4]+'_full.npz'
    if not __import__('pathlib').Path(path).exists():path=ROOT/path.removeprefix(REMOTE+'/')
    return read(path)

def fit(panel):
    folder=ROOT/'baselines'/panel['dataset'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'selection.json').exists():return
    start=time.monotonic();tr=load_role(panel,'train');tf=load_role(panel,'train',True);val=load_role(panel,'val');vf=load_role(panel,'val',True);q=load_role(panel,'query');qf=load_role(panel,'query',True)
    labels=panel['targets'];units=sorted(set(map(str,tr['unit'])))
    def mean(data,unit,label):return data['x'][(data['unit']==unit)&(data['label']==label)].mean(0,dtype=np.float64)
    wtunits=[u for u in units if np.any((tr['unit']==u)&(tr['label']=='control'))]
    grand_anchor=np.mean([mean(tr,u,'control') for u in wtunits],axis=0)
    grand_full=np.mean([mean(tf,u,'control') for u in wtunits],axis=0)
    trainmean=[];response=[];features=[];outcomes=[]
    for i,label in enumerate(labels):
        treated=[u for u in units if np.any((tr['unit']==u)&(tr['label']==label))]
        y=[];delta=[]
        for unit in treated:
            measured=mean(tr,unit,label)
            if panel['paired_training_units']:anchor=mean(tr,unit,'control');full=mean(tf,unit,'control')
            else:anchor=grand_anchor;full=grand_full
            y.append(measured);delta.append(measured-anchor);features.append(np.r_[full,np.eye(len(labels))[i]]);outcomes.append(measured-anchor)
        trainmean.append(np.mean(y,axis=0));response.append(np.mean(delta,axis=0))
    trainmean=np.array(trainmean);response=np.array(response);features=np.array(features);outcomes=np.array(outcomes)
    dual=np.linalg.solve(features@features.T+10*np.eye(len(features)),outcomes)
    def predict(data,full,unit):
        anchor=mean(data,unit,'control');f=mean(full,unit,'control')
        x=np.array([np.r_[f,np.eye(len(labels))[i]] for i in range(len(labels))])
        return np.stack([np.repeat(anchor[None],len(labels),axis=0),trainmean,anchor+response,anchor+x@features.T@dual],axis=1)
    validation=[]
    for unit in panel['val_units']:
        mask=(val['unit']==unit)&(val['label']==labels[0])
        if not mask.any():continue
        query=unit if panel['paired_training_units'] else next(u for u in panel['val_units'] if np.any((val['unit']==u)&(val['label']=='control')))
        prediction=predict(val,vf,query);truth=np.array([mean(val,unit,t) for t in labels]);validation.append(np.mean((prediction-truth[:,None])**2,axis=2))
    errors=np.mean(validation,axis=(0,1));selected=int(np.argmin(errors));assert np.isfinite(errors).all()
    predictions=[]
    for unit in panel['test_units']:
        query=unit if panel['paired_training_units'] else str(q['unit'][0])
        predictions.append(predict(q,qf,query))
    np.savez_compressed(folder/'predictions.npz',all_candidates=np.array(predictions),units=np.array(panel['test_units']),labels=np.array(labels),genes=tr['genes'],query_cell_id=q['cell_id'])
    write(folder/'selection.json',dict(names=NAMES,selected_candidate=selected,selected_name=NAMES[selected],validation_mse=errors.tolist(),alpha=10,
        test_expression_loaded=False,paired_training_units=panel['paired_training_units'],training_units=panel['train_units'],validation_units=panel['val_units'],
        full_input_genes=len(tf['genes']),wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print(json.dumps(dict(dataset=panel['dataset'],baseline=NAMES[selected],validation_mse=errors.tolist())),flush=True)

def main():
    for path in sorted((ROOT/'sources').glob('*_Panel_Inventory.json')):
        for panel in json.loads(path.read_text()):fit(panel)

if __name__=='__main__':main()
