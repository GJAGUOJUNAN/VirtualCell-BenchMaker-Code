"""Read accepted native assets and copy only small provenance/source records."""
import hashlib
import json
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / 'external_validation/genetic_followup_20261203/code'))
from common import connect, execute


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    client = connect()
    sftp = client.open_sftp()
    try:
        folder = ROOT / 'sources/native_assets'
        folder.mkdir(parents=True, exist_ok=True)
        remote_repo = '/home/gja/最终版_Benchmark_运行环境/models/repos/MAP/repo'
        for relative in ['MAP/model/pert.py', 'README.md']:
            with sftp.open(remote_repo + '/' + relative, 'rb') as source:
                payload = source.read()
            target = folder / ('MAP_' + Path(relative).name)
            target.write_bytes(payload)
            target.with_suffix(target.suffix + '.source.json').write_text(json.dumps(dict(
                remote_path=remote_repo + '/' + relative,
                sha256=hashlib.sha256(payload).hexdigest(), read_only=True), indent=2), encoding='utf-8')
        code = """import os,json,hashlib
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import torch
torch.set_num_threads(2)
from pathlib import Path
p=Path('/data/gja/最终版_Benchmark/13_Model_Deployment_Completion_v1/model_assets/MAP/Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt')
d=torch.load(p,map_location='cpu',weights_only=False)
print(json.dumps(dict(path=str(p),gene_symbols=list(d),source_sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),weights_exported=False,model_fitting=False)))
"""
        command = '/home/gja/最终版_Benchmark_运行环境/envs/vc_state_ascend/bin/python -c ' + shlex.quote(code)
        record = json.loads(execute(client, command))
        (folder / 'MAP_official_gene_vocabulary.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        genes = json.loads((ROOT / 'sources/GSE306429/observed_genes.json').read_text(encoding='utf-8'))
        shared = sorted(set(genes) & set(record['gene_symbols']))
        gate = dict(dataset='GSE306429', source_genes=len(genes), matched_genes=len(shared),
                    accepted_native_minimum=128, exact_symbols=True, ortholog_conversion=False,
                    gate_passed=len(shared) >= 128, scope='Full source feature list, not a final training-HVG panel',
                    matched_gene_symbols=shared, model_fit=False)
        (ROOT / 'sources/GSE306429/MAP_gene_gate.json').write_text(json.dumps(gate, indent=2), encoding='utf-8')
        print(json.dumps({k: v for k, v in gate.items() if k != 'matched_gene_symbols'}), flush=True)
        commands = [
            "find /data/gja -maxdepth 6 -name 'celloracle_mm10.parquet' -print 2>/dev/null",
            "command -v STAR; command -v samtools; command -v kallisto; command -v velocyto; command -v prefetch; command -v fasterq-dump; true",
        ]
        for command in commands:
            output = execute(client, command)
            print(output, flush=True)
            if 'celloracle_mm10.parquet' in output:
                for remote in output.splitlines():
                    if remote.endswith('/celloracle_mm10.parquet'):
                        sftp.get(remote, str(folder / 'celloracle_mm10.parquet'))
                        break
    finally:
        sftp.close()
        client.close()


if __name__ == '__main__':
    main()
