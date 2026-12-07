"""Resource revision based on training throughput alone, not on test results."""
import datetime,hashlib,json
from pathlib import Path
F=Path(__file__).resolve().parents[1];parent=F/'protocol/locked_protocol.json'
revision=dict(version=2,parent_protocol_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_budget_seconds=1800,training_best_seconds=43200,cpu_threads=8,ram_gib=64,npu_cards_at_most=1,npu_hbm_gib=32,hpo_candidates=3,seeds=[11017,22039,33071],reason='Observed native CMonge official batch512 raw256 training throughput:approximately201 steps in553s under8-core affinity. Official10000 iterations needs about7.6h, so4h best-configuration ceiling would systematically truncate a CPU-native method. Best ceiling increased to12h for ALL models before any final fair comparison. Fixed-budget leaderboard remains30min training cap, separately labelled.',decision_inputs='Native training time,official iteration count and device compatibility only; no test scores or relative model performance used.',completed_trial_policy='Existing fits remain admissible only when their stopping rule would be unchanged by the expanded ceiling (native epoch limit or validation plateau below the old cap). Old4h-budget-limited best trials must be extended/re-executed with provenance retained.',rounding='Training cap checked between native optimizer steps; initialization/compilation and validation costs measured. Inference separately measured; no CPU/NPU FLOP or monetary equivalence claimed.',original_baselines='Unchanged. Additional optimized portfolios separate, never test-selected.')
p=F/'protocol/effective_protocol.json'
if p.exists():assert json.loads(p.read_text())['version']==2
else:p.write_text(json.dumps(revision,ensure_ascii=False,indent=2))
archive=F/'sources/revisions';archive.mkdir(exist_ok=True)
for name in ['state_native_trial.py','gperturb_native_trial.py','cmonge_native_trial.py','celloracle_native_trial.py','dspin_native_trial.py','cpu_model_queue.py']:
 source=F/'code'/name
 if source.exists():
  h=hashlib.sha256(source.read_bytes()).hexdigest();(archive/(source.stem+'_'+h+'.py')).write_bytes(source.read_bytes())
print('EFFECTIVE_PROTOCOL_V2_BEST12H_BUDGET30MIN; exact previous source revisions retained')
