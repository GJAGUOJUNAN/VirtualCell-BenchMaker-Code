"""Launch the new-root dispatcher, without signaling or restarting any native fit."""
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]

def main():
    assert ROOT==Path('/data/gja/virtual_cell_native_completion_20261204')
    receipt=ROOT/'sources/dispatcher_process.json'
    if receipt.exists():
        old=json.loads(receipt.read_text());folder=Path('/proc',str(old['pid']))
        try:
            state=folder.joinpath('stat').read_text().rsplit(')',1)[1].split()[0]
            args=folder.joinpath('cmdline').read_bytes().decode().split('\0')
            if state!='Z' and str(ROOT/'code/dispatch.py') in args:raise RuntimeError('Exact new-root dispatcher is still active; retain it')
        except FileNotFoundError:pass
    (ROOT/'logs').mkdir(exist_ok=True)
    with (ROOT/'logs/dispatcher.log').open('a') as log:
        process=subprocess.Popen([sys.executable,str(ROOT/'code/dispatch.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd=ROOT)
    data=dict(pid=process.pid,started_utc=datetime.now(timezone.utc).isoformat(),scope=str(ROOT),native_signals_sent=0)
    receipt.write_text(json.dumps(data,indent=2));print(json.dumps(data),flush=True)

if __name__=='__main__':main()
