"""Check existing native pretrained-vocabulary gates on the new mouse panels only."""
import hashlib
import json
import os
from pathlib import Path
import time

os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
BENCH=Path('/data/gja/最终版_Benchmark')


def main():
    ready=json.loads((ROOT/'sources/TCDD2022_panel_ready.json').read_text())
    vocab_path=BENCH/'reports/15_Fair_Model_Comparison/runtime/assets/scGPT_pan_cancer/vocab.json'
    map_path=BENCH/'13_Model_Deployment_Completion_v1/model_assets/MAP/Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt'
    vocab=json.loads(vocab_path.read_text())
    maps=torch.load(map_path,map_location='cpu',weights_only=False)
    rows=[]
    for fold in ready['folds']:
        with np.load(fold['roles']['train']['path'],allow_pickle=False) as z:genes=list(map(str,z['genes']))
        rows.append(dict(fold=fold['fold'],genes=len(genes),example_source_gene_symbols=genes[:16],
                         CRISP_exact_official_vocab_matches=sum(g in vocab for g in genes),
                         MAP_exact_official_vocab_matches=sum(g in maps for g in genes)))
    result=dict(status='NATIVE_PRETRAINED_INPUT_GATE_CHECKED',study='TCDD2022',source_species='Mus musculus',
                checked_unix=time.time(),models=['CRISP','MAP'],folds=rows,
                original_native_gates=dict(CRISP='matched_genes>0 in prepare_crisp_native_features_v2.py',MAP='len(matched)>=128 in map_native_cpu_trial_v10.py'),
                sources=dict(CRISP=str(vocab_path),MAP=str(map_path)),
                scGPT_vocab_sha256=hashlib.sha256(vocab_path.read_bytes()).hexdigest(),
                actions='Exact source symbols only. No uppercasing, inferred orthologs, invented protein embeddings or modification of published assets',
                training_or_prediction_performed=False,source_test_expression_loaded=False,
                scope='Suitability of these locked mouse panels and currently accepted native pretrained assets only, not a global species-support claim about either model')
    output=ROOT/'results/feasibility';output.mkdir(parents=True,exist_ok=True)
    (output/'TCDD_pretrained_input_gate.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
