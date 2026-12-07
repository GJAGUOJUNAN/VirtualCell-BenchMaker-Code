"""Freeze mouse and dose folds from original metadata, before loading expression."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / "sources/metadata/GSE184506_metadata.txt.gz"
    by_mouse, cells = {}, defaultdict(list)
    with gzip.open(path,"rt") as handle:
        for row in csv.DictReader(handle,delimiter="\t"):
            if row["NAME"] in ("NAME","TYPE"): continue
            mouse=row["orig.ident"]
            identity=dict(dose=float(row["Dose"]),library_batch=row["Library_batch"],sequencing_batch=row["Sequencing_batch"])
            assert by_mouse.setdefault(mouse,identity)==identity
            if row["celltype"] in {"Portal Hepatocytes","Central Hepatocytes"} and row["outlier"]=="FALSE":
                cells[mouse].append(row["NAME"])
    groups=defaultdict(list)
    for mouse,identity in by_mouse.items():groups[identity["dose"]].append(mouse)
    eligible={dose:sorted(values,key=int) for dose,values in groups.items()
              if len(values)==3 and min(len(cells[m]) for m in values)>=128}
    assert 0. in eligible
    folds=[]
    for index in range(3):
        roles={role:[values[(index+offset)%3] for dose,values in sorted(eligible.items())]
               for role,offset in (("train",0),("val",1),("test",2))}
        assert all(set(roles[a]).isdisjoint(roles[b]) for a,b in (("train","val"),("train","test"),("val","test")))
        folds.append(dict(fold=index,roles=roles))
    output=dict(status="METADATA_COHORT_LOCKED_NATIVE_COMPATIBILITY_PENDING",source="GSE184506",
                metadata_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_mice=len(by_mouse),
                selected_mice=sum(map(len,eligible.values())),dose_groups=eligible,
                excluded_doses={str(d):dict(mice=len(v),minimum_hepatocytes=min(len(cells[m]) for m in v),
                                           reason="Three mice and at least128 hepatocytes per mouse required for the prespecified train/validation/test rotation")
                                for d,v in groups.items() if d not in eligible},
                celltype="Hepatocytes",author_subtypes=["Portal Hepatocytes","Central Hepatocytes"],
                celltype_selection="Pre-fit metadata-based parent-cell-type union retains the dose range. Portal-only would drop dose30 because one mouse has84 portal cells. No expression effect or model score used.",
                cells_per_mouse=128,folds=folds,physical_mouse_map=by_mouse,
                minimum_selected_cell_count=min(len(cells[m]) for v in eligible.values() for m in v),
                query="Vehicle mouse in each held-out role; treated and vehicle mice are different animals, not paired within an animal",
                hierarchy="Each mouse is held out once across3 overlapping-training folds. Report all18 unique animals and the shared vehicle reference. Folds and seeds are not independent biological repeats.",
                genes="Top256 variance non-MT/non-ERCC genes from training-role RNA only; no test-fitted feature selection",
                models=["CMonge","CPA","CRISP","CellOT","MAP","PRnet","chemCPA","scPILOT","scVIDR"],
                expression_values_loaded=False)
    (ROOT / "protocol/TCDD2022_cohort.json").write_text(json.dumps(output,indent=2)+"\n")
    rows=[]
    for mouse in sorted(set(m for v in eligible.values() for m in v),key=int):
        chosen=sorted(cells[mouse],key=lambda barcode:hashlib.sha256(("external_tcdd_20261203:"+barcode).encode()).hexdigest())[:128]
        rows.extend(dict(barcode=barcode,mouse=mouse,dose=by_mouse[mouse]["dose"]) for barcode in chosen)
    (ROOT / "protocol/TCDD2022_selected_cells.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(dict(source_mice=len(by_mouse),selected_mice=output["selected_mice"],dose_groups=eligible,
                          cells=len(rows),folds=3,minimum_selected_cell_count=output["minimum_selected_cell_count"])))


if __name__=="__main__":main()
