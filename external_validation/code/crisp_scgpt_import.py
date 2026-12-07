"""Import the official embedding path without unused scBank/HF storage imports.

All model/tokenizer/collator/embedding function source is unchanged. The package
facade only avoids scgpt.__init__ importing the unrelated scBank DataBank.
"""
import importlib
import logging
from pathlib import Path
import sys
import types

NATIVE=Path('/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison/runtime/repos/scGPT/scgpt')


def load_native_scgpt():
    assert 'scgpt' not in sys.modules, 'Use in a fresh process; never replace a live imported model'
    package=types.ModuleType('scgpt');package.__path__=[str(NATIVE)]
    package.logger=logging.getLogger('scgpt');sys.modules['scgpt']=package
    tasks=types.ModuleType('scgpt.tasks');tasks.__path__=[str(NATIVE/'tasks')]
    sys.modules['scgpt.tasks']=tasks
    return importlib.import_module('scgpt.tasks.cell_emb').embed_data
