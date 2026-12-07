"""Predeclare temporal sampling before any phase15 temporal fit or selection."""
import hashlib,json
from pathlib import Path
F=Path(__file__).resolve().parents[1]
assert not any((F/'runs').glob('*/*_scNODE/*/fit.json'))
protocol=dict(version=1,primary_mean_mse='Full frozen test unit mean RNA MSE, unchanged original gene space and baseline arrays',legacy_energy='Retain original per-model test and original baseline sample indices, reconstructed with accepted original prediction length and seed. New predictions sampled at that same n; do not let changed prediction length change the baseline sample.',legacy_seed='modern stage-column:20261105+original_prediction_unit_index; original label-column:20261104',shared_energy='Additional matched-sampling Energy Distance, same mathematical endpoint. Per dataset/unit n=min(256,test rows,original baseline rows,min original five-model energy sample sizes). Fix test and baseline indices across all models and seeds.',shared_seed='First8 hex digits of SHA256(dataset+":"+unit), deterministic independent streams for observed/baseline/model/optimized baseline',optimized_energy='Additional validation-selected baseline, exactly same observed cells, n and genes as corresponding model energy; point baseline repeats the one predicted point n times',ranking='Legacy Energy across models only on identical observed/base sampling signatures. Shared Energy independent table, never replace legacy scores or mix protocols.',seeds_are_not_biological_replicates=True,test_tuning=False)
p=F/'protocol/temporal_scoring_v1.json'
if p.exists():assert json.loads(p.read_text())==protocol
else:p.write_text(json.dumps(protocol,indent=2))
print('TEMPORAL_SCORING_LOCKED',hashlib.sha256(p.read_bytes()).hexdigest())
