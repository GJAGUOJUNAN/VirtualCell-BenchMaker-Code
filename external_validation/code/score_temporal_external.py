"""Select the strong baseline on calibration donors and score only completed native repeats."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/"runs/temporal_native_v1"
DATASET="EVC_Jerber2021"
MODELS=("MIOFlow","PROFET","TIGON","scChronos","scNODE")
SEEDS=(11017,22039,33071)
NAMES=("no_change","training_stage_mean","mean_response_transfer","half_response_transfer","ridge_response_alpha10")


def read(path):
    with np.load(path,allow_pickle=False) as archive:return dict(archive)


def main():
    status=json.loads((ROOT/"temporal_run_status.json").read_text())
    assert status["status"]=="PREDICTIONS_COMPLETE" and len(status["completed"])==15
    panel=json.loads((ROOT/"panels/Jerber2021/manifest.json").read_text())
    train,val,validation_query,query=(read(Path(panel["roles"][name]["path"])) for name in ("train","val","validation_query","query"))
    donors=sorted(set(train["group"]))
    source=np.stack([train["x"][(train["group"]==d)&(train["label"]==11)].mean(0,dtype=np.float64) for d in donors])
    target=np.stack([train["x"][(train["group"]==d)&(train["label"]==52)].mean(0,dtype=np.float64) for d in donors])
    mean_source,mean_target=source.mean(0),target.mean(0)
    response=target-source
    centered=source-mean_source
    coefficients=centered.T@np.linalg.solve(centered@centered.T+10*np.eye(len(source)),response-response.mean(0))

    def predictions(x):
        return [x,mean_target,x+mean_target-mean_source,x+.5*(mean_target-mean_source),
                x+response.mean(0)+(x-mean_source)@coefficients]
    errors=[]
    for donor in sorted(set(val["group"])):
        x=validation_query["x"][validation_query["group"]==donor].mean(0,dtype=np.float64)
        y=val["x"][val["group"]==donor].mean(0,dtype=np.float64)
        errors.append([float(np.mean((p-y)**2)) for p in predictions(x)])
    validation_mse=np.mean(errors,axis=0)
    selected=int(np.argmin(validation_mse))
    output=ROOT/"results/temporal"
    output.mkdir(parents=True,exist_ok=True)
    (output/"baseline_selection.json").write_text(json.dumps(dict(candidates=NAMES,validation_donor_macro_mse=validation_mse.tolist(),
                                                                selected=NAMES[selected],test_used=False,paired_training_donors=len(donors)),indent=2))
    # Test target expression is opened only after all15 native predictions exist.
    truth=read(Path(panel["roles"]["test"]["path"]))
    rows=[]
    summaries=[]
    for model in MODELS:
        for seed in SEEDS:
            paths=list((WORK/"runs/budget"/(DATASET+"_"+model)).glob(f"repeat_c*_s{seed}/predictions.npz"))
            assert len(paths)==1,(model,seed)
            prediction=read(paths[0])
            assert np.array_equal(prediction["genes"],train["genes"])
            assert set(prediction["labels"])=={52}
            assert set(prediction["donors"])==set(truth["group"])
            unit_rows=[]
            for donor in sorted(set(truth["group"])):
                indices=np.flatnonzero((prediction["donors"]==donor)&(prediction["labels"]==52))
                assert len(indices)==1
                estimate=prediction["pred"][indices[0]].mean(0,dtype=np.float64)
                observed=truth["x"][truth["group"]==donor].mean(0,dtype=np.float64)
                x=query["x"][query["group"]==donor].mean(0,dtype=np.float64)
                simple=predictions(x)[selected]
                model_mse=float(np.mean((estimate-observed)**2))
                baseline_mse=float(np.mean((simple-observed)**2))
                assert np.isfinite(model_mse) and baseline_mse>0
                pool,=set(truth["batch"][truth["group"]==donor])
                row=dict(model=model,seed=seed,donor=str(donor),pool=str(pool),day=52,
                         model_mse=model_mse,baseline_mse=baseline_mse,gain_pct=100*(1-model_mse/baseline_mse),
                         predicted_cells=int(prediction["pred"][indices[0]].shape[0]),observed_cells=int((truth["group"]==donor).sum()))
                unit_rows.append(row);rows.append(row)
            mm=float(np.mean([r["model_mse"] for r in unit_rows]));bm=float(np.mean([r["baseline_mse"] for r in unit_rows]))
            summaries.append(dict(model=model,seed=seed,donors=len(unit_rows),model_mse=mm,baseline_mse=bm,
                                  gain_pct=100*(1-mm/bm)))
    for name,records in (("donor_scores.csv",rows),("seed_summary.csv",summaries)):
        with (output/name).open("w",newline="",encoding="utf-8-sig") as handle:
            writer=csv.DictWriter(handle,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
    decisions=[]
    for model in MODELS:
        gains=[r["gain_pct"] for r in summaries if r["model"]==model]
        decisions.append(dict(model=model,seed_gains_pct=gains,decision="PASS" if all(v>1 for v in gains) else "FAIL"))
    result=dict(study="Jerber2021",models=5,native_fits=15,test_donors=12,test_experimental_pools=3,
                baseline=NAMES[selected],decisions=decisions,
                inference_scope="One original external study, observed-stage prediction across held-out donors/pools. No unseen-time extrapolation, biological independence of seeds, or universal external validity claim.")
    (output/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    status.update(status="SCORED",test_scores_opened=True)
    (ROOT/"temporal_run_status.json").write_text(json.dumps(status,indent=2))
    print(json.dumps(result),flush=True)


if __name__=="__main__":main()
