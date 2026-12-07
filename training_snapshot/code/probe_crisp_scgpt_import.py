import sys,traceback,importlib.util,json
from pathlib import Path
import torch,torch_npu
F=Path(__file__).resolve().parents[1];sys.path.insert(0,str(F/'runtime/repos/scGPT'))
for name in ['torchtext','scgpt','CRISP']:
 try:
  if name=='CRISP':sys.path.insert(0,'/home/gja/最终版_Benchmark_运行环境/models/repos/CRISP/repo')
  __import__(name);print('IMPORT_OK',name,flush=True)
 except Exception:traceback.print_exc()
