"""Offline mean-expression MSE/gain replication using Python standard library only."""
import csv,gzip,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def mse(x,y):return math.fsum((a-b)**2 for a,b in zip(x,y))/len(x)
def main():
    with gzip.open(ROOT/'results/mean_expression_source.json.gz','rt',encoding='utf-8') as f:data=json.load(f)
    truth=data['truth'];targets=data['targets'];animals=data['animals'];baseline=data['baseline_candidates'];scored={}
    with (ROOT/'results/fit_scores.csv').open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):scored[row['model'],int(row['seed'])]=row
    for pred in data['predictions']:
        name,seed=pred['model'],pred['seed'];candidate=data['baseline_selection'][pred['baseline_scope']]['selected_candidate'];errors=[];be=[]
        for i,animal in enumerate(animals):
            for j,target in enumerate(pred['labels']):
                k=targets.index(target);errors.append(mse(pred['prediction'][i][j],truth[i][k]));be.append(mse(baseline[i][k][candidate],truth[i][k]))
        em=math.fsum(errors)/len(errors);bm=math.fsum(be)/len(be);gain=100*(1-em/bm);row=scored[name,seed]
        for value,key in [(em,'model_mse'),(bm,'baseline_mse'),(gain,'gain_percent')]:assert math.isclose(value,float(row[key]),rel_tol=1e-10,abs_tol=1e-10),(name,seed,key,value,row[key])
    assert len(scored)==len(data['predictions'])
    print(json.dumps(dict(status='OFFLINE_MSE_AND_GAIN_REPRODUCTION_PASS',native_fits=len(scored),independent_test_animals=len(animals),source='Frozen animal/target/gene means, not a replay of model training')))

if __name__=='__main__':main()
