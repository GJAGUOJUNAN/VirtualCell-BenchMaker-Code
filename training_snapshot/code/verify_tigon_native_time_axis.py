import os,sys,ast,json,importlib.util,time
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
from pathlib import Path
F=Path(__file__).resolve().parents[1]
from resource_lease import acquire_cpu_block
lease,lock=acquire_cpu_block(8)
import numpy as np,torch
torch.set_num_threads(8);path=F/'code/tigon_native_cpu_trial_v2.py';spec=importlib.util.spec_from_file_location('native_tigon_time_probe',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']=='D008')
with np.load(panel['roles']['train']['path'],allow_pickle=False) as z:tr=dict(z)
times=np.unique(tr['label']).astype(float);pca=m.PCA(n_components=3,whiten=True,random_state=11017);pca.fit_transform(tr['x'].astype(np.float64));model=m.UOT(in_out_dim=3,hidden_dim=16,n_hiddens=4,activation='Tanh');run=F/'runs/budget/D008_TIGON/repeat_c0_s11017';checkpoint=run/'best_checkpoint.pt'
if not checkpoint.exists():checkpoint=run/'last_checkpoint.pt'
model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True));source=tr['x'][tr['label']==times[0]][:8];assert len(source)>0
node=next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='predict');scope=dict(np=np,torch=torch,model=model,pca=pca,dev='cpu',times=times,odeint=m.odeint);exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
requested=[float(times[0]),float(times[0]-1),float(times[0]+1)];pred,diag=scope['predict'](source,requested,77129);assert len(pred)==3 and all(a.shape==(len(source),len(tr['genes'])) and np.isfinite(a).all() for a in pred)
latent=pca.transform(source).astype(np.float32);ids=np.random.default_rng(77129).choice(len(latent),len(latent),replace=True,p=np.ones(len(latent))/len(latent));expected=pca.inverse_transform(latent[ids]).astype(np.float32);assert np.allclose(expected,pred[0],rtol=1e-6,atol=1e-6)
r=dict(status='NATIVE_TIGON_ZERO_FORWARD_BACKWARD_QUERY_CHECK_PASS',dataset='D008',checkpoint=str(checkpoint),native_adapter_sha256=m.sha(path),requested=requested,zero_matches_native_initial_projection_and_growth_sampling=True,finite_forward_backward=True,cpu_resource_lease=lease,technical_verification_only=True,no_test_expression_loaded=True,unix=time.time());(F/'protocol/TIGON_native_time_axis_verification.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
