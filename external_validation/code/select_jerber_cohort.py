"""Lock external donor/pool splits using metadata and conservative HipSci donor deduplication."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent.parent
OLD_META = PROJECT / "08_66套数据下载与24模型独立部署/data/official_processed/D065/cell_metadata_cols.tsv"
SEED = "external_20261203_donor_pool_split_v1"


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def order(value): return hashlib.sha256((SEED+":"+str(value)).encode()).hexdigest()


def main():
    with OLD_META.open(encoding="utf-8") as handle:
        fields = handle.readline().rstrip("\r\n").split("\t")
        donor_column = fields.index("donor")+1
        old_donors = {row.rstrip("\r\n").split("\t")[donor_column] for row in handle}
    old_donors = {value for value in old_donors if re.fullmatch("[a-z]{4}", value)}
    base = ROOT / "sources/metadata"
    cat = json.loads((base / "Jerber2021_categories.json").read_text())
    with np.load(base / "Jerber2021_metadata.npz", allow_pickle=False) as archive:
        meta = dict(archive)
    names = cat["donor_id"]
    donor_codes = {}
    for index,name in enumerate(names):
        match = re.fullmatch(r"HPSI\w+-([a-z]{4})_\d+", name)
        if match:
            donor_codes[index] = match.group(1)
    overlap = {index for index,code in donor_codes.items() if code in old_donors}
    untreated = cat["treatment"].index("NONE")
    indices, pools = defaultdict(list), defaultdict(set)
    for index,(donor,pool,timepoint,treatment) in enumerate(zip(meta["donor_id"],meta["pool_id"],meta["time_point"],meta["treatment"])):
        donor,pool,timepoint = int(donor),int(pool),int(timepoint)
        if donor not in donor_codes or donor in overlap or treatment != untreated:
            continue
        indices[donor,timepoint].append(index)
        pools[donor].add(pool)
    # Multiple clone lines from the same donor code remain one biological identity.
    code_to_lines = defaultdict(list)
    for line,code in donor_codes.items():
        code_to_lines[code].append(line)
    duplicate_codes = {code for code,lines in code_to_lines.items() if len(lines)>1}
    eligible = [donor for donor in pools if len(pools[donor])==1 and donor_codes[donor] not in duplicate_codes
                and all(len(indices[donor,timepoint])>=16 for timepoint in range(3))]
    by_pool = defaultdict(list)
    for donor in eligible:
        by_pool[next(iter(pools[donor]))].append(donor)
    pool_order = sorted(by_pool, key=lambda p:order(cat["pool_id"][p]))
    result = dict(status="METADATA_SELECTION_PENDING", source_donor_lines=len(names),
                  old_D065_donor_codes=len(old_donors), overlapping_line_ids=len(overlap),
                  overlap_donor_names=[names[index] for index in sorted(overlap)],
                  eligible_unique_donors=len(eligible), independent_pools=len(by_pool),
                  donors_per_pool={cat["pool_id"][p]:len(by_pool[p]) for p in pool_order},
                  restrictions="Untreated, at least16 cells on each real day11/day30/day52; remove all old D065 donor codes, duplicate donor clones, unmapped donors and cross-pool donors",
                  metadata_hashes={p.name:digest(p) for p in (OLD_META,base/"Jerber2021_categories.json",base/"Jerber2021_metadata.npz")},
                  selection_seed=SEED, expression_values_loaded=False)
    if len(pool_order) >= 3 and len(eligible)>=24:
        split = {name:[] for name in ("train","val","test")}
        # Assign entire pools to roles; maximize sample use, without expression outcomes.
        test_target = max(8, round(.25*len(eligible)))
        val_target = max(6, round(.15*len(eligible)))
        remaining = list(pool_order)
        for role,target in (("test",test_target),("val",val_target)):
            while len(split[role]) < target and len(remaining)> (2 if role=="test" else 1):
                split[role].extend(by_pool[remaining.pop(0)])
        split["train"] = [donor for pool in remaining for donor in by_pool[pool]]
        if min(len(split[role]) for role in split)>=4:
            result.update(status="METADATA_COHORT_LOCKED_NATIVE_COMPATIBILITY_PENDING",
                          cohorts={role:dict(donors=[names[d] for d in sorted(values)],
                                              donor_indices=sorted(values),
                                              pools=sorted({cat["pool_id"][next(iter(pools[d]))] for d in values}))
                                   for role,values in split.items()},
                          train_times_days=[11,30],validation_target_day=30,test_target_day=52,
                          query_day=11,cells_per_donor_time=16,
                          native_models=["MIOFlow","PROFET","TIGON","scChronos","scNODE"],
                          predefined_tasks=[dict(id="forecast52",train_days=[11,30],validation_day=30,test_day=52),
                                            dict(id="interpolate30",train_days=[11,52],validation_day=52,test_day=30)],
                          feature_selection="Common top256 variance genes on training-cohort day11 cells only; exclude MT-/ERCC genes; same features for both tasks",
                          independence="12 distinct test donors in3 held-out experimental pools; donor and pool hierarchy must both be reported. Two tasks are not two independent original studies.")
            all_roles = {donor:role for role,values in split.items() for donor in values}
            rows = []
            for donor,role in sorted(all_roles.items()):
                wanted = [0,1,2]
                for timepoint in wanted:
                    chosen = sorted(indices[donor,timepoint],key=order)[:16]
                    rows.extend(dict(source_row=index, donor_index=donor, donor=names[donor],role=role,
                                     day=[11,30,52][timepoint],pool=cat["pool_id"][next(iter(pools[donor]))])
                                for index in chosen)
            (ROOT / "protocol/Jerber2021_selected_rows.json").write_text(json.dumps(rows,indent=2)+"\n")
    (ROOT / "protocol/Jerber2021_cohort.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("overlap_donor_names","metadata_hashes","cohorts")},ensure_ascii=True))
    if "cohorts" in result:
        print(json.dumps({role:dict(donors=len(value["donors"]),pools=value["pools"]) for role,value in result["cohorts"].items()}))


if __name__ == "__main__":
    main()
