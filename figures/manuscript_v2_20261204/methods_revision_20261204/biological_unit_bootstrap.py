"""Conditional pool-then-donor bootstrap on saved Jerber errors. No model fitting."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[2]

def main():
    source=REPO/'external_validation/results/temporal/donor_scores.csv'
    df=pd.read_csv(source)
    units=df[['donor','pool']].drop_duplicates().sort_values(['pool','donor']).reset_index(drop=True)
    assert len(units)==12 and units.donor.nunique()==12 and units.pool.nunique()==3
    pools=units.pool.unique()
    rng=np.random.default_rng(20261205)
    # One shared weight matrix across models; all fixed-fit seeds are averaged.
    weights=np.zeros((20000,len(units)),dtype=int)
    for i in range(20000):
        for pool in rng.choice(pools,size=len(pools),replace=True):
            ids=np.flatnonzero(units.pool.eq(pool))
            np.add.at(weights[i],rng.choice(ids,size=len(ids),replace=True),1)
    rows=[]
    for model, sub in df.groupby('model'):
        errors=sub.groupby(['donor','pool'])[['model_mse','baseline_mse']].mean().reset_index()
        fixed=units.merge(errors,on=['donor','pool'],validate='one_to_one')
        e=fixed.model_mse.to_numpy(); b=fixed.baseline_mse.to_numpy()
        gains=100*(1-(weights@e)/(weights@b))
        low,high=np.quantile(gains,[.025,.975])
        rows.append(dict(model=model,donors=12,pools=3,bootstrap_draws=20000,
                         point_gain_pct=100*(1-e.sum()/b.sum()),conditional_lower_pct=low,
                         conditional_upper_pct=high,
                         scope='Fixed predictions; resample pools then donors; only 3 pools; exploratory conditional interval'))
    pd.DataFrame(rows).to_csv(OUT/'Jerber_pool_donor_bootstrap.csv',index=False,encoding='utf-8-sig')
    (OUT/'Jerber_bootstrap_provenance.json').write_text(json.dumps(dict(
        source=source.relative_to(REPO).as_posix(),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        seed=20261205,draws=20000,confidence_level=.95,interval='percentile',quantiles=[.025,.975],quantile_method='linear',
        generator='NumPy default_rng PCG64',
        statistic='100*(1-sum(resampled seed-mean model MSE)/sum(resampled baseline MSE))',
        seed_handling='Average paired donor errors over three computational seeds before resampling',
        scope='Fixed fitted predictions; no retraining, cell bootstrap, seed-as-biological-replicate, or confirmatory significance test'),indent=2),encoding='utf-8')
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__': main()
