import sys,inspect,json,ast
from pathlib import Path
E=Path('/home/gja/最终版_Benchmark_运行环境');R=Path('/data/gja/最终版_Benchmark/14_Priority96_Real_Runs_v1')
import torch,torch_npu
sys.path.append(str(E/'envs/vc_perturbnet/lib/python3.10/site-packages'));sys.path.insert(0,str(R/'runners'))
from perturbnet_genetic_adapter import load
print(load(E/'models/repos/PerturbNet/repo'))
from perturbnet.cinn.flow import Net2NetFlow_scVIGenoFlow
from perturbnet.genotypevae.genotypeVAE import GenotypeVAE_Customize
from perturbnet.net2net.modules.flow.flatflow import ConditionalFlatCouplingFlow
from scvi.core.modules import VAE
print('IMPORTS_OK',inspect.signature(VAE),inspect.signature(ConditionalFlatCouplingFlow))
for f in ['scvi/model/_scvi.py','scvi/core/trainers/trainer.py','scvi/core/trainers/inference.py']:
 p=E/'envs/vc_perturbnet/lib/python3.10/site-packages'/f
 tree=ast.parse(p.read_text())
 for n in ast.walk(tree):
  if isinstance(n,ast.FunctionDef) and n.name in ['train','__init__']:
   if f.endswith('_scvi.py') or n.name=='train':print(f,ast.get_source_segment(p.read_text(),n)[:10000])
