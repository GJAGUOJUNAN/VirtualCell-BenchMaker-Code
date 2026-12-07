import sys
from pathlib import Path
import torch,torch_npu,numpy
sys.path.append('/home/gja/最终版_Benchmark_运行环境/envs/vc_regvelo_py310/lib/python3.10/site-packages')
sys.path.insert(0,'/home/gja/最终版_Benchmark_运行环境/models/repos/RegVelo/repo/src')
from regvelo import REGVELOVI
from lightning.pytorch.accelerators import Accelerator
print('REGVELO_NATIVE_IMPORT_PASS',torch.__version__,numpy.__version__)
