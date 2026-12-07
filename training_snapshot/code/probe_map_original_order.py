import sys,faulthandler
faulthandler.enable();sys.path.append('/home/gja/最终版_Benchmark_运行环境/envs/vc_map/lib/python3.11/site-packages')
import numpy,pandas,torch,torch_npu
from rdkit import Chem
print('ORIGINAL_IMPORT_ORDER_PASS',numpy.__version__,Chem.MolToSmiles(Chem.MolFromSmiles('CCO')),flush=True)
