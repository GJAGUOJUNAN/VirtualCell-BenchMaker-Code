import sys,faulthandler
from pathlib import Path
faulthandler.enable();F=Path(__file__).resolve().parents[1];sys.path.insert(0,str(F/'runtime/compat/map_numpy126'));sys.path.append('/home/gja/最终版_Benchmark_运行环境/envs/vc_map/lib/python3.11/site-packages')
import numpy,torch,torch_npu
from rdkit import Chem
print('MAP_RDKIT_IMPORT_PASS',numpy.__version__,Chem.MolToSmiles(Chem.MolFromSmiles('CCO')),flush=True)
