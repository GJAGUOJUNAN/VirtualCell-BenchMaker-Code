import importlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
importlib.import_module(sys.argv[1]);print('NATIVE_IMPORT_PASS',sys.argv[1])
