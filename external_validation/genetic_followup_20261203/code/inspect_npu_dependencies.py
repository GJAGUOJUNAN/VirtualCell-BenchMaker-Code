"""Read installed versions and actual native imports before isolated dependency setup."""
import json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];ENV=Path('/home/gja/最终版_Benchmark_运行环境/envs')

def main():
    code="import importlib.util,importlib.metadata,json;print(json.dumps({x:dict(present=bool(importlib.util.find_spec(x)),version=importlib.metadata.version(x) if importlib.util.find_spec(x) else None) for x in ['torch','torchvision','timm','einops','safetensors']}))"
    for name in ['vc_state_ascend','vc_scdfm']:
        result=subprocess.run([str(ENV/name/'bin/python'),'-c',code],capture_output=True,text=True,timeout=30);print(name,result.stdout,result.stderr,flush=True)
    source=Path('/home/gja/最终版_Benchmark_运行环境/models/repos/scDFM/repo/src/models/origin/model.py')
    print('\n'.join(source.read_text().splitlines()[:7]),flush=True)

if __name__=='__main__':main()
