"""Prepare isolated work roots only; never launch historical dispatchers."""
import hashlib,importlib.util,json,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REMOTE=Path('/data/gja/virtual_cell_genetic_followup_20261203')
ENV=Path('/home/gja/最终版_Benchmark_运行环境/envs')

def main():
    assert ROOT==REMOTE
    manifest=json.loads((ROOT/'adapters/provenance.json').read_text())
    inventory=json.loads((ROOT/'sources/Panel_Inventory.json').read_text()) if (ROOT/'sources/Panel_Inventory.json').exists() else []
    for adapter in manifest:
        work=ROOT/'work'/(adapter['model']+'_'+adapter['backend']);(work/'code').mkdir(parents=True,exist_ok=True)
        (work/'sources').mkdir(exist_ok=True);(work/'protocol').mkdir(exist_ok=True)
        source=ROOT/'adapters'/adapter['file'];assert hashlib.sha256(source.read_bytes()).hexdigest()==adapter['adapted_sha256']
        target=work/'code/native_external.py'
        if target.exists() and target.read_bytes()!=source.read_bytes():
            assert not any((work/'runs').glob('**/status.json')),'Never replace an adapter after a probe or fit has started'
            previous=work/'sources/unrun_adapter_before_batching.py';assert not previous.exists();shutil.copyfile(target,previous)
        shutil.copyfile(source,target)
        shutil.copyfile(ROOT/'adapters/resource_lease.py',work/'code/resource_lease.py')
        (work/'sources/adapter_provenance.json').write_text(json.dumps(adapter,indent=2))
        (work/'protocol/effective_protocol.json').write_text(json.dumps(dict(training_budget_seconds=1800,no_new_HPO=True,training_best_seconds=43200)))
        if inventory:(work/'sources/Panel_Inventory.json').write_text(json.dumps(inventory,indent=2))
    results=[]
    code="import importlib.util,json,sys;print(json.dumps(dict(version=sys.version.split()[0],available={x:bool(importlib.util.find_spec(x)) for x in ['torch_npu','torchdiffeq','state','celloracle']})))"
    for name in ['vc_state_ascend','vc_gears','vc_perturbnet','vc_squidiff','vc_scdfm','vc_celloracle']:
        result=subprocess.run([str(ENV/name/'bin/python'),'-c',code],capture_output=True,text=True,timeout=30)
        results.append(dict(environment=name,exit_code=result.returncode,output=result.stdout.strip()))
    (ROOT/'sources/native_runtime_compatibility.json').write_text(json.dumps(results,indent=2));print(json.dumps(results),flush=True)

if __name__=='__main__':main()
