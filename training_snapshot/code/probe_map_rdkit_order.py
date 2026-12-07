import sys,faulthandler
from pathlib import Path
faulthandler.enable();sys.path.append('/home/gja/最终版_Benchmark_运行环境/envs/vc_map/lib/python3.11/site-packages')
import numpy,torch,torch_npu
if sys.argv[1]=='late':import pandas
from rdkit import Chem
if sys.argv[1]=='early':import pandas
print('RDKIT_ORDER_PASS',sys.argv[1],numpy.__version__,Chem.MolToSmiles(Chem.MolFromSmiles('CCO')),flush=True)
