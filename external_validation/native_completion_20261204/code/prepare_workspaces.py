"""Prepare native workspaces and inherited CPU resource helpers locally."""
import json
import shutil
from common import ROOT,REPO,write,sha

def main():
    models=[]
    for path in sorted((ROOT/'sources').glob('*_Panel_Inventory.json')):
        model=path.name.split('_Panel_Inventory')[0];panels=json.loads(path.read_text(encoding='utf-8'));work=ROOT/'work'/(model+'_cpu')
        for folder in ['code','sources','protocol']: (work/folder).mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/'adapters'/(model+'_cpu.py'),work/'code/native_external.py')
        shutil.copy2(REPO/'training_snapshot/code/resource_lease.py',work/'code/resource_lease.py')
        write(work/'sources/Panel_Inventory.json',panels);write(work/'protocol/effective_protocol.json',dict(training_budget_seconds=1800))
        if model=='MAP':shutil.copy2(ROOT.parent/'candidate_checks_20261204/sources/native_assets/chemical_embedding_provenance.json',work/'sources/chemical_embedding_provenance.json')
        models.append(model)
    write(ROOT/'sources/prepared_workspaces.json',dict(models=models,new_HPO=False,original_frozen_results_modified=False))
    print('Prepared workspaces',models,flush=True)

if __name__=='__main__':main()
