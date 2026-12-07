"""Create an isolated phase; never change legacy inputs or outputs."""
import csv,datetime,hashlib,json,subprocess
from pathlib import Path
R=Path('/data/gja/最终版_Benchmark/14_Priority96_Real_Runs_v1');F=Path(__file__).resolve().parents[1]
for name in ['protocol','sources','configs','runs','logs','baselines','results','compatibility']: (F/name).mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name in ['Priority96_Run_Status.json','Panel_Inventory.json','Result_File_Inventory.json']:
 p=R/name;(F/'sources'/name).write_bytes(p.read_bytes())
s=json.loads((R/'Priority96_Run_Status.json').read_text());assert s['scored_count']==92
protocol=dict(version=1,locked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),roster_sha256=sha(R/'frozen_96_pairs.json'),seeds=[11017,22039,33071],hpo_seed=44089,candidates_per_pair_per_board=3,selection='Frozen validation mean RNA error, condition/stage macro; no test-based selection. If no frozen validation, precommit official reference configuration and report validation unavailable; do not create a new split.',precision='FP32 default. Reduced precision only after model-level numerical checks, separately labelled.',leaderboard_A=dict(name='best_reasonable_native',maximum_training_wall_seconds_per_trial=14400,checkpoint_selection='validation only; no claim of convergence if cap reached',convergence='native objective trace and validation plateau, model-specific minimum exposure and patience fixed before test scoring'),leaderboard_B=dict(name='fixed_resource_envelope',maximum_training_wall_seconds_per_trial=1800,cpu_threads=8,memory_gib=64,npu_cards_at_most=1,npu_hbm_gib=32,comparison='Same maximum resource bundle and wall-time cap, not a claim that CPU/NPU operations or costs are equivalent. Report backend strata, CPU core-seconds, NPU allocated seconds and measured utilization separately.'),baseline_policy='Original accepted baselines remain immutable and compulsory. Optimized track-specific simple baselines are ADDITIONAL controls, selected on frozen validation only, and separately named.',test_sealing='Do not load test expression in training/HPO. Requested condition identities are task metadata. Test truth is opened only after a configuration is locked.',npu_policy='User selected current Ascend server; explicit torch_npu backend ports require forward/backward parity and actual-device proof. JAX/TF or unsupported ops retain documented native CPU path; no CUDA-equivalence claim.',history='Do not overwrite or delete original92 runs. New outputs cannot count as fair-complete until native review, HPO, three seeds, convergence/budget records, baseline comparison and both boards are all checked.')
p=F/'protocol/locked_protocol.json'
if p.exists():
 old=json.loads(p.read_text());assert old['roster_sha256']==protocol['roster_sha256'];protocol=old
else:p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
rows=[]
for row in s['rows']:
 x=dict(dataset=row['dataset'],model=row['model'],track=row['track'],historical_status=row['status'],historical_run=row.get('run_path',''),fair_status='NATIVE_NA_RETAINED' if row['status']=='NOT_APPLICABLE_NATIVE_TASK' else 'AWAITING_NATIVE_CONFIGURATION_AND_BACKEND_REVIEW',required_seeds=3,completed_best_seeds=0,completed_budget_seeds=0)
 rows.append(x)
p=F/'Matrix96_Fair_Status.json'
if not p.exists():p.write_text(json.dumps(dict(stage='ACTIVE',rows=rows,scored_applicable_pairs=92,native_na=4,fair_complete_pairs=0),ensure_ascii=False,indent=2))
models={x['model']:x['track'] for x in rows};plans=[]
cpu={'CMonge':'JAX original implementation; no validated native Ascend backend','PROFET':'TensorFlow original implementation; no validated native Ascend backend','D-SPIN':'Native CPU pseudo-likelihood and MCMC','CellOracle':'Native CPU GRN fit and simulation'}
for model,track in models.items():
 item=next(x for x in s['rows'] if x['model']==model and x['status']=='REAL_PREDICTION_SCORED');fit=Path(item['run_path'])/'fit.json'
 repo=Path('/home/gja/最终版_Benchmark_运行环境/models/repos')/model/'repo'
 configs=list(repo.rglob('*.yaml'))[:30] if repo.exists() else []
 plans.append(dict(track=track,model=model,preferred_backend='CPU' if model in cpu else 'Ascend_NPU_after_native_parity',backend_reason=cpu.get(model,'Native PyTorch backend port; CUDA support does not imply native NPU support'),native_config_status='REVIEW_PENDING',historical_configuration=str(fit),historical_configuration_sha256=sha(fit),official_repo=str(repo),source_commit=item['source_commit'],official_config_candidates=[str(p) for p in configs],cpu_threads=8,ram_cap_gib=64,precision='float32',minimum_seeds=3,candidate_configs=3,training_cap_best_s=14400,training_cap_budget_s=1800,convergence_status='NOT_YET_TESTED'))
(F/'configs/Model24_Hardware_Training_Plan.json').write_text(json.dumps(plans,ensure_ascii=False,indent=2))
with (F/'configs/Model24_Hardware_Training_Plan.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(plans[0]));w.writeheader();w.writerows(plans)
(F/'protocol/Hardware_Observed.txt').write_text(subprocess.run(['npu-smi','info'],capture_output=True,text=True).stdout)
(F/'README.md').write_text('# 公平计算与统一复评\n\n本阶段进行中，尚未形成24模型公平复评结论。固定96组，保留4组原生不适用，92组适用。至少3个种子，两套独立排行榜；历史结果和Baseline不变。新增优化Baseline另表比较。\n\n协议：protocol/locked_protocol.json；硬件与训练配置审核：configs/Model24_Hardware_Training_Plan.json；实际训练：runs/；当前矩阵状态：Matrix96_Fair_Status.json。\n')
print('PHASE15_INITIALIZED',len(models),'models',len(rows),'pairs')
