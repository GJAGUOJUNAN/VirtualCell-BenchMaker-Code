"""Native TensorFlow PROFET GPA and force matching with documented stage budgets."""
import argparse,ast,hashlib,json,os,resource,sys,time,traceback
from pathlib import Path
import numpy as np
from resource_lease import acquire_cpu_block,budget_for_board
F=Path(__file__).resolve().parents[1];REPO=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/PROFET/repo/PROFET');sys.path.insert(0,str(REPO))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
SCRIPT_SHA=sha(Path(__file__))
def read(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def main():
 ap=argparse.ArgumentParser()
 for name in ['dataset','board','phase']:ap.add_argument('--'+name,required=True)
 for name,default in [('candidate',0),('seed',44089)]:ap.add_argument('--'+name,type=int,default=default)
 a=ap.parse_args();out=F/'runs'/a.board/(a.dataset+'_PROFET')/(a.phase+'_c'+str(a.candidate)+'_s'+str(a.seed));out.mkdir(parents=True,exist_ok=True);assert not (out/'fit.json').exists();lease,lock=acquire_cpu_block(8);state=dict(model='PROFET',dataset=a.dataset,board=a.board,phase=a.phase,candidate=a.candidate,seed=a.seed,pid=os.getpid(),card=None,cpu_resource_lease=lease)
 def save(**kw):
  state.update(kw);tmp=out/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(out/'status.json')
 save(status='NATIVE_BACKEND_PARITY')
 try:
  import tensorflow as tf
  tf.config.threading.set_intra_op_parallelism_threads(8);tf.config.threading.set_inter_op_parallelism_threads(1)
  from models.discriminator import GPA,compute_learning_rate_quantile_based,calc_ke
  from models.velocityfield import VelocityField
  tf.keras.utils.set_random_seed(a.seed);np.random.seed(a.seed);rng=np.random.default_rng(a.seed);panel=next(x for x in json.loads((F/'sources/Panel_Inventory.json').read_text()) if x['dataset']==a.dataset);tr=read(panel['roles']['train']['path']);val=read(panel['roles']['val']['path']);times=np.unique(tr['label']).astype(float);dim=len(tr['genes']);factor=[1.,.5,2.][a.candidate];cap=budget_for_board(a.board);beg=time.monotonic();cpu_beg=time.process_time();history=[];gpa_records=[];interval_data=[];durations=[];steps=0;val_s=0;best=float('inf');bad=0;stop='official_GPA5000_and_force_matching20000';physical=times-times[0];gpa_total_cap=cap*.7;gpa_interval_cap=gpa_total_cap/(len(times)-1)
  protocol=dict(version=1,backend='Official TensorFlow CPU; no validated native Ascend TensorFlow backend',GPA='Official GPA.yaml128x3 discriminator,5 updates,LR.001,5000 particle steps,max fLip threshold.05,save20; all frozen source particles',force_matching='Official64x4 spectral-normalized field,LR5e-5,20000 steps,25 temporal samples and up to1000 particles/interval',HPO='3 shared LR scales[1,.5,2] apply GPA discriminator and field; particle quantile step uses official alpha2/5000',stage_budget='At most70% of training cap divided equally among observed GPA intervals, remaining wall time for native force matching. Unused GPA allowance remains available to force matching. No test/validation performance used for allocation.',time_conversion='Native kinetic-energy rolling stopping time,window500; native interval duration/max-ratio conversion, zero physical origin; unchanged original RNA endpoint',selection='Frozen validation Mean RNA MSE; no validation default candidate0')
  p=F/'protocol/PROFET_native_stage_budget_v1.json'
  if p.exists():assert json.loads(p.read_text())==protocol
  else:p.write_text(json.dumps(protocol,indent=2))
  # Exact native kinetic-energy stopping-time helper without importing CLI script.
  fn=next(n for n in ast.parse((REPO/'run_ForceMatching.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='rolling_stopping_time');scope=dict(np=np,p={'limsup_window':500});exec(compile(ast.Module(body=[fn],type_ignores=[]),str(REPO/'run_ForceMatching.py'),'exec'),scope)
  save(status='NATIVE_TRAINING',stage='GPA',precision='FP32',cpu_threads=8,budget_cap_seconds=cap,stage_budget_protocol_sha256=sha(p))
  for interval in range(len(times)-1):
   source=tr['x'][tr['label']==times[interval]];target=tr['x'][tr['label']==times[interval+1]];initial=source.astype(np.float32).copy();particle=tf.Variable(initial);truth=tf.constant(target,dtype=tf.float32);particle_lr,_,_=compute_learning_rate_quantile_based([source,target],alpha=2/5000);assert particle_lr>0
   parameters=dict(activation_ftn=['relu','relu'],N_dim=dim,N_fnn_layers=[dim,128,128,128],N_conditions=1,L=1.,eps=.5);gpa=GPA(parameters,dict(f='KL',formulation='DV',par=[],reverse=False),dict(P_label=None,Q_label=None),truth,tf.Variable(.001*factor,trainable=False),5,'adam');trajectories=[];velocities=[];losses=[];kinetic=[];dps=[];stage_start=time.monotonic();reason='official5000_steps'
   for step in range(1,5001):
    if step>20 and time.monotonic()-stage_start>=gpa_interval_cap:reason='predeclared_GPA_stage_budget';break
    loss,_=gpa.train(particle);dps.append(gpa.calc_vectorfield(particle));particle,dps,dp=gpa.step(particle,tf.constant(particle_lr,dtype=tf.float32),dps,'forward_euler');assert np.isfinite(float(loss)) and np.isfinite(particle.numpy()).all();steps+=1;losses.append(float(loss));kinetic.append(float(calc_ke(dp,len(initial))))
    if step%20==0:trajectories.append(particle.numpy().copy());velocities.append(-dp.numpy());save(stage='GPA',interval=interval,stage_step=step,steps=steps,elapsed_seconds=time.monotonic()-beg)
    if step>20 and float(loss)<.05:reason='native_fLip_threshold';break
   assert len(velocities)>0
   convergence_index=int(scope['rolling_stopping_time'](np.abs(kinetic),window=500));keep=int(convergence_index/20)
   # Native helper can select too early to provide a saved force-matching sample.
   # Preserve all records and report incompatibility instead of inventing a trajectory.
   assert keep>=1,dict(error='Native kinetic stopping leaves zero saved trajectories',dataset=a.dataset,interval=interval,convergence_index=convergence_index,steps=len(kinetic))
   velocities=np.asarray(velocities[:keep]);positions=np.asarray([initial]+trajectories[:keep-1]);duration=convergence_index*float(particle_lr);assert duration>0;cache=out/('gpa_interval_'+str(interval)+'.npz');np.savez_compressed(cache,velocity=velocities,position=positions,duration=duration,loss=np.asarray(losses),kinetic_energy=np.asarray(kinetic),particle_learning_rate=particle_lr);interval_data.append((velocities,positions));durations.append(duration);gpa_records.append(dict(interval=interval,particle_steps=len(kinetic),discriminator_updates=5*len(kinetic),stop_reason=reason,seconds=time.monotonic()-stage_start,kinetic_stopping_index=convergence_index,saved_force_matching_points=len(velocities),duration=duration,source_cells=len(source),target_cells=len(target)))
  ratios=np.asarray(durations)/np.diff(times);ratio_max=float(ratios.max());relative=ratios/ratio_max;numerical=physical*ratio_max;vf=VelocityField(dim,[64]*4,5e-5*factor,a.seed);before=[v.numpy().copy() for v in vf.net.trainable_variables];fmsteps=0;fm_start=time.monotonic();valq=read(panel['roles']['query']['path']) if a.dataset=='D065' and len(val['x']) else None
  def predict(source,target):
   end=float((float(target)-times[0])*ratio_max);assert end>0;dt=float(np.nextafter(end/256.,0.));trajectory=vf.integrate(source,end,dt);assert len(trajectory)==257;return np.asarray(trajectory[-1])
  def validate():
   if not len(val['x']):return None
   errors=[]
   for target in sorted(set(val['label'])):
    donors=sorted(set(val['group'][val['label']==target].astype(str))) if a.dataset=='D065' else ['']
    for donor in donors:
     mask=val['label']==target
     if donor:mask&=val['group'].astype(str)==donor
     source=valq['x'][valq['group'].astype(str)==donor] if donor else tr['x'][tr['label']==times[0]];estimate=predict(source,target);truth=val['x'][mask]
     if not np.isfinite(estimate).all():return float('inf')
     errors.append(float(np.mean((estimate.astype(np.float64).mean(0)-truth.astype(np.float64).mean(0))**2)))
   return float(np.mean(errors))
  save(stage='FORCE_MATCHING',gpa_intervals_completed=len(interval_data),ratio_max=ratio_max)
  for step in range(1,20001):
   if time.monotonic()-beg>=cap:stop='wall_time_budget_reached';break
   xs=[];ys=[];ts=[]
   for i,(velocities,positions) in enumerate(interval_data):
    t_ids=rng.choice(len(velocities),25,replace=False) if len(velocities)>25 else np.arange(len(velocities));n_x=positions.shape[1];ids=rng.choice(n_x,1000,replace=False) if n_x>1000 else np.arange(n_x);delta=(numerical[i+1]-numerical[i])/len(velocities)
    for j in t_ids:xs.append(positions[j,ids]);ys.append(velocities[j,ids]*relative[i]);ts.append(np.full((len(ids),1),numerical[i]+delta*j,np.float32))
   loss=vf.train(tf.constant(np.vstack(xs)),tf.constant(np.vstack(ts)),tf.constant(np.vstack(ys)));assert np.isfinite(float(loss));fmsteps=step;steps+=1
   if step%500==0:
    tic=time.monotonic();vm=validate();val_s+=time.monotonic()-tic
    if vm is not None and np.isfinite(vm):
     if vm<best:best=vm;bad=0;vf.net.save_weights(str(out/'best_weights.h5'))
     else:bad+=1
    history.append(dict(force_matching_step=step,loss=float(loss),validation_mean_rna_mse=vm if vm is not None and np.isfinite(vm) else None,validation_nonfinite=vm is not None and not np.isfinite(vm),elapsed=time.monotonic()-beg));(out/'training_trace.json').write_text(json.dumps(history,indent=2));save(stage='FORCE_MATCHING',force_matching_steps=step,steps=steps,elapsed_seconds=time.monotonic()-beg)
    if step>=5000 and vm is not None and np.isfinite(vm) and bad>=8:stop='predeclared_validation_plateau';break
  assert fmsteps>0,'Native force-matching stage must actually train';vf.net.save_weights(str(out/'last_weights.h5'));change=max(float(np.max(np.abs(v.numpy()-b))) for v,b in zip(vf.net.trainable_variables,before));assert change>0
  record=dict(state,steps=steps,gpa_intervals=gpa_records,force_matching_steps=fmsteps,training_seconds=time.monotonic()-beg-val_s,validation_seconds=val_s,best_validation_mse=best if np.isfinite(best) else None,stop_reason=stop,convergence_claim=stop=='predeclared_validation_plateau' and all(x['stop_reason']=='native_fLip_threshold' for x in gpa_records),max_parameter_change=change,physical_training_times=times.tolist(),interval_durations=durations,ratio_max=ratio_max,relative_ratios=relative.tolist(),candidate_lr_scale=factor,stage_budget_protocol_sha256=sha(p),native_GPA_source_sha256=sha(REPO/'models/discriminator.py'),native_field_source_sha256=sha(REPO/'models/velocityfield.py'),native_force_matching_source_sha256=sha(REPO/'run_ForceMatching.py'),adapter_sha256=SCRIPT_SHA,test_expression_loaded=False,test_query_controls_used_for_hpo=False,backend='Official TensorFlow CPU FP32;8-core affinity, no native Ascend TF backend installed; no Torch/NPU substitution',validation_source='D065 validation donor day0 only; other datasets earliest training stage',native_pipeline='Full RNA,GPA128x3,5000 max/native threshold,kinetic rolling-stop,64x4 native spectral field,20000 max,original ratio and time conversion')
  (out/'backend_parity.json').write_text(json.dumps(dict(status='NATIVE_TENSORFLOW_CPU_BOTH_STAGES_TRAINED',no_backend_conversion=True,max_parameter_change=change,GPA_steps=sum(x['particle_steps'] for x in gpa_records),force_matching_steps=fmsteps),indent=2))
  if a.phase=='repeat':
   if (out/'best_weights.h5').exists():vf.net.load_weights(str(out/'best_weights.h5'))
   q=read(panel['roles']['query']['path']);requested=np.asarray(panel['roles']['test']['labels'],dtype=float);preds=[];labels=[];donors=[];tic=time.monotonic()
   if a.dataset=='D065':
    old=next(x for x in json.loads((F/'sources/Priority96_Run_Status.json').read_text())['rows'] if x['model']=='PROFET' and x['dataset']==a.dataset);oldpred=read(Path(old['run_path'])/'predictions.npz');sources=[(d,q['x'][q['group'].astype(str)==d]) for d in sorted(set(oldpred['donors'].astype(str)))]
   else:sources=[('',q['x'] if len(q['x']) else tr['x'][tr['label']==times[0]])]
   for donor,source in sources:
    if len(source)<256 and not donor:source=np.tile(source,(int(np.ceil(256/len(source))),1))[:256]
    for target in requested:preds.append(predict(source,target));labels.append(target);donors.append(donor)
   arrays=dict(pred=np.asarray(preds),labels=np.asarray(labels),genes=tr['genes'])
   if a.dataset=='D065':arrays['donors']=np.asarray(donors,dtype=str)
   assert np.isfinite(arrays['pred']).all(),'Native prediction nonfinite; no posthoc clipping or imputation';np.savez_compressed(out/'predictions.npz',**arrays);record['inference_seconds']=time.monotonic()-tic
  record.update(total_seconds=time.monotonic()-beg,cpu_process_seconds=time.process_time()-cpu_beg,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);(out/'fit.json').write_text(json.dumps(record,indent=2));save(status='PREDICTION_COMPLETE' if a.phase=='repeat' else 'HPO_TRAINING_COMPLETE',best_validation_mse=record['best_validation_mse'])
 except Exception:save(status='REVIEW_REQUIRED',error=traceback.format_exc());raise
if __name__=='__main__':main()
