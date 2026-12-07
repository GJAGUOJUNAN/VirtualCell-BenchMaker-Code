"""Build train/calibration/query/truth panels after the independent donor/pool split is locked."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz

ROOT = Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    receipt_path=ROOT / "sources/Jerber2021_selected_expression_receipt.json"
    receipt=json.loads(receipt_path.read_text())
    expression_path=ROOT / "raw/Jerber2021/selected_author_expression.npz"
    assert sha(expression_path)==receipt["selected_matrix_sha256"]
    raw=load_npz(expression_path)
    original_rows=np.load(ROOT / "raw/Jerber2021/selected_source_rows.npy",allow_pickle=False)
    selected_path=ROOT / "protocol/Jerber2021_selected_rows.json"
    assert sha(selected_path)==receipt["selected_rows_sha256"]
    selection={row["source_row"]:row for row in json.loads(selected_path.read_text())}
    metadata=[selection[int(index)] for index in original_rows]
    genes=np.asarray(json.loads((ROOT / "sources/Jerber2021_metadata/genes.json").read_text()),dtype=str)
    assert raw.shape==(len(metadata),len(genes))
    roles=np.array([row["role"] for row in metadata])
    days=np.array([row["day"] for row in metadata],dtype=int)
    donors=np.array([row["donor"] for row in metadata])
    pools=np.array([row["pool"] for row in metadata])
    initial=raw[(roles=="train")&(days==11)].astype(np.float64)
    variance=np.asarray(initial.power(2).mean(0)-np.square(initial.mean(0))).ravel()
    unique,counts=np.unique(genes,return_counts=True)
    duplicate=set(unique[counts>1])
    eligible=np.array([not gene.startswith(("MT-","ERCC-")) and gene not in duplicate for gene in genes])
    available=np.flatnonzero(eligible&np.isfinite(variance)&(variance>0))
    chosen=np.sort(available[np.argsort(-variance[available],kind="stable")[:256]])
    assert len(chosen)==256
    values=raw[:,chosen].toarray().astype(np.float32)
    assert np.isfinite(values).all() and values.min()>=0
    target=ROOT / "panels/Jerber2021"
    target.mkdir(parents=True,exist_ok=True)
    mapping={
        "train":roles=="train",
        "val":(roles=="val")&(days==52),
        "validation_query":(roles=="val")&(days==11),
        "query":(roles=="test")&(days==11),
        "test":(roles=="test")&(days==52),
    }
    inventory={}
    for role,keep in mapping.items():
        path=target/(role+".npz")
        np.savez_compressed(path,x=values[keep],label=days[keep],group=donors[keep],batch=pools[keep],
                            genes=genes[chosen],cell_id=np.asarray([f"Jerber2021:source_row:{index}" for index in original_rows[keep]]))
        inventory[role]=dict(path=str(path.resolve()),sha256=sha(path),cells=int(keep.sum()),
                             labels=sorted(set(map(int,days[keep]))),donors=len(set(donors[keep])),pools=sorted(set(pools[keep])))
    for first,second in (("train","val"),("train","test"),("val","test")):
        assert set(donors[mapping[first]]).isdisjoint(donors[mapping[second]])
        assert set(pools[mapping[first]]).isdisjoint(pools[mapping[second]])
    manifest=dict(dataset="EVC_Jerber2021",source_study="Jerber2021",roles=inventory,
                  manifest=dict(task="cross_donor_observed_stage_prediction",query_day=11,test_target=[52],
                                training_days=[11,30,52],validation_day=52,test_day=52),
                  measured_genes=len(genes),scoring_genes=genes[chosen].tolist(),
                  feature_selection="Training-cohort day11 only; same256 features for all models and baselines",
                  source_normalization="Original author-normalized RNA values, unchanged",
                  scope="Prediction of day52 in12 unseen donors from3 held-out pools, after training on all three observed stages in29 other donors. No unseen-time extrapolation claim.",
                  sources=receipt)
    (target/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (ROOT/"sources/Jerber2021_panel_ready.json").write_text(json.dumps(dict(status="PANELS_READY",manifest_sha256=sha(target/"manifest.json"),roles=inventory),indent=2))
    print(json.dumps(dict(status="PANELS_READY",roles={role:dict(cells=row["cells"],donors=row["donors"],labels=row["labels"]) for role,row in inventory.items()})),flush=True)


if __name__=="__main__":main()
