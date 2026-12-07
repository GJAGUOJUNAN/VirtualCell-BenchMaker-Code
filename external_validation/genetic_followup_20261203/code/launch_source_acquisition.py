"""Durable acquisition of this explicitly authorized new study only."""
import json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SCRIPT=str(ROOT/'code/acquire_shen_sources.py')


def main():
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            argv=[a.decode() for a in (proc/'cmdline').read_bytes().split(b'\0') if a]
            assert SCRIPT not in argv, f'Existing acquisition PID{proc.name}'
        except (OSError,ProcessLookupError):continue
    (ROOT/'logs').mkdir(exist_ok=True);(ROOT/'sources').mkdir(exist_ok=True)
    with (ROOT/'logs/shen_download.log').open('a') as log:
        process=subprocess.Popen(['python3','-u',SCRIPT],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    result=dict(pid=process.pid,script=SCRIPT,started_unix=time.time(),scope='Only new GSE274058 original source acquisition')
    (ROOT/'sources/source_process.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
