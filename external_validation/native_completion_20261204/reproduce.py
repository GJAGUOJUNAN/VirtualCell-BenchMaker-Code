"""Python3.10+ standard-library replay of frozen per-unit mean-vector MSEs."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def readcsv(name):
    with (ROOT/'results'/name).open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))

def mse(prediction,truth):
    assert len(prediction)==len(truth)>0
    return math.fsum((a-b)**2 for a,b in zip(prediction,truth))/len(truth)

def main():
    closeout=ROOT/'closeout.json'
    if closeout.exists():
        frozen=json.loads(closeout.read_text(encoding='utf-8'))
        for name,expected in frozen['frozen_sha256'].items():
            path=(ROOT/name).resolve();path.relative_to(ROOT.resolve())
            assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,('Frozen completion input changed',name)
    with gzip.open(ROOT/'results/score_vectors.json.gz','rt',encoding='utf-8') as stream:records=json.load(stream)['records']
    fits={(r['model'],r['dataset'],int(r['seed'])):r for r in readcsv('fit_scores.csv')}
    seeds={(r['model'],int(r['seed'])):r for r in readcsv('seed_scores.csv')}
    units={(r['model'],r['dataset'],int(r['seed']),r['unit'],r['target']):r for r in readcsv('unit_scores.csv')}
    collected={};seen=set();seen_units=set()
    for record in records:
        key=record['model'],record['dataset'],record['seed'];assert key in fits and key not in seen;seen.add(key)
        errors=[];baselines=[]
        assert len(record['units'])==len(record['prediction'])==len(record['baseline'])==len(record['truth'])
        for unit,pred,base,truth in zip(record['units'],record['prediction'],record['baseline'],record['truth']):
            assert len(record['targets'])==len(pred)==len(base)==len(truth)
            for target,p,b,t in zip(record['targets'],pred,base,truth):
                mm=mse(p,t);bm=mse(b,t);errors.append(mm);baselines.append(bm)
                uk=key+(unit,target);assert uk in units and uk not in seen_units;seen_units.add(uk)
                for field,value in [('model_mse',mm),('baseline_mse',bm),('gain_percent',100*(1-mm/bm))]:
                    assert math.isclose(value,float(units[uk][field]),rel_tol=1e-10,abs_tol=1e-10),(uk,field)
        mm=math.fsum(errors)/len(errors);bm=math.fsum(baselines)/len(baselines);gain=100*(1-mm/bm)
        for field,value in [('model_mse',mm),('baseline_mse',bm),('gain_percent',gain)]:assert math.isclose(value,float(fits[key][field]),rel_tol=1e-10,abs_tol=1e-10),(key,field)
        sk=record['model'],record['seed'];pair=collected.setdefault(sk,([],[]));pair[0].extend(errors);pair[1].extend(baselines)
    assert seen==set(fits)
    assert seen_units==set(units)
    for key,(errors,baselines) in collected.items():
        mm=math.fsum(errors)/len(errors);bm=math.fsum(baselines)/len(baselines)
        for field,value in [('model_mse',mm),('baseline_mse',bm),('gain_percent',100*(1-mm/bm))]:assert math.isclose(value,float(seeds[key][field]),rel_tol=1e-10,abs_tol=1e-10),(key,field)
    qc=ROOT/'protocol/CellOracle_QC_review_disposition.json'
    if qc.exists():
        disposition=json.loads(qc.read_text(encoding='utf-8'))
        for seed,expected in zip([11017,22039,33071],disposition['preserved_all_accession_seed_gains_percent']):
            assert math.isclose(float(seeds['CellOracle',seed]['gain_percent']),expected,rel_tol=1e-10,abs_tol=1e-10), 'QC classification must not alter the12 exploratory numeric results'
    print(json.dumps(dict(status='OFFLINE_PER_UNIT_VECTOR_REPRODUCTION_PASS',native_fits=len(fits),unit_target_scores=len(units),seed_aggregates=len(seeds),scope='Available frozen scores only; full training needs native environments and source RNA')))

if __name__=='__main__':main()
