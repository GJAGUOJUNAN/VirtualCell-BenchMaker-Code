"""Score only completed CRISP fits, retaining the original six-donor/celltype hierarchy."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'runs/Fergusson2025_CRISP_v1'
SOURCE=Path('/data/gja/virtual_cell_independent_validation_20261202')


def read(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)


def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def main():
    status_path=ROOT/'fergusson_crisp_run_status.json';status=json.loads(status_path.read_text())
    assert status['status']=='PREDICTIONS_COMPLETE' and len(status['completed'])==9
    output=ROOT/'results/fergusson_crisp';output.mkdir(parents=True,exist_ok=True)
    inventory=json.loads((WORK/'sources/Panel_Inventory.json').read_text());choices=[]
    for panel in inventory:
        choice=json.loads((SOURCE/f'baselines/fold{panel["fold"]}/selection.json').read_text())
        assert not choice['test_expression_loaded'] and choice['selected_candidate']==int(np.argmin(choice['validation_mse']))
        choices.append(dict(choice,fold=panel['fold'],source='Original frozen independent-study validation selection'))
    (output/'baseline_selection.json').write_text(json.dumps(choices,indent=2))
    unit_rows=[]
    for panel in inventory:
        fold=panel['fold'];query=read(panel['roles']['query']['path'])
        path=Path(panel['roles']['test']['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==panel['roles']['test']['sha256']
        truth=read(path);baseline=read(SOURCE/f'baselines/fold{fold}/predictions.npz')
        assert np.array_equal(truth['genes'],query['genes']) and np.array_equal(truth['genes'],baseline['genes'])
        choice=choices[fold];assert np.array_equal(baseline['selected'],baseline['all_candidates'][:,choice['selected_candidate']])
        assert set(query['donor'])==set(truth['donor']) and len(set(query['donor']))==2
        assert len(baseline['units'])==16
        observed=np.asarray([truth['x'][truth['unit']==u].mean(0,dtype=np.float64) for u in baseline['units']])
        baseline_error=np.mean((baseline['selected']-observed)**2,axis=1)
        for seed in status['seeds']:
            directory=WORK/'runs/budget'/(panel['dataset']+'_CRISP')/f'repeat_c0_s{seed}'
            pred=read(directory/'predictions.npz');fit=json.loads((directory/'fit.json').read_text())
            assert np.array_equal(pred['genes'],truth['genes']) and np.array_equal(pred['query_control'],query['x'])
            assert fit['test_expression_loaded'] is False and len(fit['celltype_context'])==8
            label,=pred['labels'];assert set(truth['label'])=={label}
            assert pred['pred'].shape==(1,len(query['x']),256)
            for i,unit in enumerate(baseline['units']):
                donor,kind=str(unit).split('::',1);mask=query['unit']==unit;assert mask.any()
                estimate=pred['pred'][0,mask].mean(0,dtype=np.float64)
                mse=float(np.mean((estimate-observed[i])**2));bm=float(baseline_error[i]);assert np.isfinite(mse) and bm>0
                unit_rows.append(dict(model='CRISP',fold=fold,seed=seed,donor=donor,celltype=kind,model_mse=mse,baseline_mse=bm,
                                      selected_baseline=choice['selected_name'],query_cells=int(mask.sum()),test_cells=int(np.sum(truth['unit']==unit))))
    grouped=defaultdict(list)
    for row in unit_rows:grouped[row['donor'],row['seed']].append(row)
    donors=[]
    for (donor,seed),rows in sorted(grouped.items()):
        assert len(rows)==len({r['celltype'] for r in rows})==8
        mm=float(np.mean([r['model_mse'] for r in rows]));bm=float(np.mean([r['baseline_mse'] for r in rows]))
        donors.append(dict(model='CRISP',fold=rows[0]['fold'],seed=seed,donor=donor,celltypes=8,model_mse=mm,baseline_mse=bm,gain_pct=100*(1-mm/bm)))
    seed_rows=[]
    for seed in status['seeds']:
        rows=[r for r in donors if r['seed']==seed];assert len(rows)==6
        mm=float(np.mean([r['model_mse'] for r in rows]));bm=float(np.mean([r['baseline_mse'] for r in rows]))
        seed_rows.append(dict(seed=seed,independent_donors=6,model_mse=mm,baseline_mse=bm,gain_pct=100*(1-mm/bm)))
    write(output/'celltype_scores.csv',unit_rows);write(output/'donor_scores.csv',donors)
    summary=dict(study='Fergusson2025',model='CRISP',native_fits=9,independent_donors=6,observed_celltypes=8,seeds=seed_rows,
                 decision='PASS' if all(r['gain_pct']>1 for r in seed_rows) else 'FAIL',
                 scope='Six paired human donors, eight celltypes equal within donor, overlapping three-fold training/validation roles. Previous CMonge study outcomes known; no claim of a never-examined source study or unknown scGPT pretraining exposure.')
    (output/'summary.json').write_text(json.dumps(summary,indent=2));status.update(status='SCORED',test_scores_opened=True)
    status_path.write_text(json.dumps(status,indent=2));print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
