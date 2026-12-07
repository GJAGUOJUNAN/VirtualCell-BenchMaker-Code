"""Reproduce completed external endpoints from archived per-unit errors, Python standard library only."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SEEDS=(11017,22039,33071)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT.parent/'output/external_validation')
    args=parser.parse_args()
    snapshot=json.loads((ROOT/'score_snapshot.json').read_text(encoding='utf-8'))
    for name,expected in snapshot['sha256'].items():
        actual=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        if actual!=expected:raise ValueError(f'Archived external input changed: {name}')
    output=[]
    for case in snapshot['cases']:
        with (ROOT/case['errors']).open(encoding='utf-8-sig',newline='') as handle:records=list(csv.DictReader(handle))
        groups=defaultdict(list)
        for row in records:groups[row['model'],int(row['seed'])].append(row)
        original=json.loads((ROOT/case['native_summary']).read_text(encoding='utf-8'))
        models=sorted({model for model,seed in groups})
        for model in models:
            gains=[]
            for seed in SEEDS:
                rows=groups[model,seed]
                assert len(rows)==case['units_per_model_seed']
                assert len({row[case['unit_field']] for row in rows})==len(rows)
                model_error=math.fsum(float(row['model_mse']) for row in rows)/len(rows)
                baseline_error=math.fsum(float(row['baseline_mse']) for row in rows)/len(rows)
                assert math.isfinite(model_error) and model_error>=0 and math.isfinite(baseline_error) and baseline_error>0
                gain=100*(1-model_error/baseline_error);gains.append(gain)
                if 'decisions' in original:
                    expected=next(row for row in original['decisions'] if row['model']==model)['seed_gains_pct'][SEEDS.index(seed)]
                else:
                    expected=next(row for row in original['seeds'] if row['seed']==seed)['gain_pct']
                assert math.isclose(gain,expected,rel_tol=1e-10,abs_tol=1e-9),(model,seed,gain,expected)
                if case.get('folds'):
                    assert len({row['fold'] for row in rows})==case['folds']
            output.append(dict(study=case['study'],model=model,seeds=list(SEEDS),seed_gains_pct=gains,
                               biological_test_units=case['units_per_model_seed'],unit=case['unit_field'],
                               decision='PASS' if all(value>1 for value in gains) else 'FAIL',
                               interpretation=case['scope']))
    args.out.mkdir(parents=True,exist_ok=True)
    result=dict(completed_scored_models=len(output),scored_native_fits=sum(case['native_fits'] for case in snapshot['cases']),
                models_passing_criterion=sum(row['decision']=='PASS' for row in output),results=output,
                scope='Reproduction from frozen per-unit RNA errors; no refitting, baseline reselection or new biological inference')
    (args.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:value for key,value in result.items() if key!='results'}))


if __name__=='__main__':main()
