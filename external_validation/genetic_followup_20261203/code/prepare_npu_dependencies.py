"""Reuse exact native timm/torchvision packages in an isolated NPU overlay.

Both source and NPU environments use Python3.11 and torch2.7.1. No environment
or model source is edited; actual native imports and later numeric gates decide
whether the overlay is usable.
"""
import hashlib,json,shutil,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];ENV=Path('/home/gja/最终版_Benchmark_运行环境/envs')

def main():
    source=ENV/'vc_scdfm/lib/python3.11/site-packages';dest=ROOT/'runtime/npu_deps';dest.mkdir(parents=True,exist_ok=True);records=[]
    code="import sys,importlib.metadata,json;print(json.dumps(dict(python=list(sys.version_info[:2]),torch=importlib.metadata.version('torch'))))"
    versions={name:json.loads(subprocess.check_output([str(ENV/name/'bin/python'),'-c',code],text=True)) for name in ['vc_scdfm','vc_state_ascend']}
    assert versions['vc_scdfm']==versions['vc_state_ascend']==dict(python=[3,11],torch='2.7.1')
    for pattern in ['timm','timm-*.dist-info','torchvision','torchvision.libs','torchvision-*.dist-info']:
        for package in source.glob(pattern):
            target=dest/package.name
            if not target.exists():shutil.copytree(package,target,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
            files={str(p.relative_to(package)):hashlib.sha256(p.read_bytes()).hexdigest() for p in package.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}
            assert all(hashlib.sha256((target/key).read_bytes()).hexdigest()==value for key,value in files.items())
            records.append(dict(package=package.name,source=str(package),files_sha256=files))
    receipt=dict(status='EXACT_NATIVE_PACKAGES_IN_ISOLATED_OVERLAY',environment_versions=versions,packages=records,original_model_environments_modified=False,model_equations_modified=False)
    (ROOT/'sources/npu_timm_overlay.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(dict(status=receipt['status'],packages=[r['package'] for r in records])),flush=True)

if __name__=='__main__':main()
