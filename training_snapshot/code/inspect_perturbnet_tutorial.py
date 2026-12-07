import json
from pathlib import Path
E=Path('/home/gja/最终版_Benchmark_运行环境')
p=E/'models/repos/PerturbNet/repo/notebooks/Tutorial_PerturbNet_Genetic.ipynb'
d=json.loads(p.read_text());print('\n'.join(''.join(c.get('source',[])) for c in d['cells'] if c.get('cell_type')=='code'))
