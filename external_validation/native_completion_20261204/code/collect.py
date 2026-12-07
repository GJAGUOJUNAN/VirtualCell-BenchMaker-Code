"""Collect only compact new-root results/provenance, never model weights or raw RNA."""
import argparse
import json
import stat
from pathlib import Path
from common import ROOT,REMOTE,connect,execute

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--score',action='store_true');args=ap.parse_args();c=connect();s=c.open_sftp();s.get_channel().settimeout(40)
    try:
        if args.score:print(execute(c,'/home/gja/最终版_Benchmark_运行环境/envs/vc_scnode/bin/python '+REMOTE+'/code/score.py'),flush=True)
        def tree(remote,local):
            try:items=s.listdir_attr(remote)
            except FileNotFoundError:return
            local.mkdir(parents=True,exist_ok=True)
            for item in items:
                src=remote+'/'+item.filename;dst=local/item.filename
                if stat.S_ISDIR(item.st_mode):tree(src,dst)
                elif item.filename.endswith(('.json','.csv','.npz','.json.gz')):
                    with s.open(src,'rb') as f:dst.write_bytes(f.read())
        tree(REMOTE+'/results',ROOT/'results');tree(REMOTE+'/baselines',ROOT/'baselines')
        for name in ['dispatch_status.json','dispatcher_process.json','MAP_import_failure_receipt.json','MAP_pretraining_import_failure_statuses.json']:
            try:
                with s.open(REMOTE+'/sources/'+name,'rb') as f:(ROOT/'sources'/name).write_bytes(f.read())
            except FileNotFoundError:pass
        for name in execute(c,"find '"+REMOTE+"/work' -type f \\( -name fit.json -o -name status.json \\) -print").splitlines():
            if not name.startswith(REMOTE+'/work/'):continue
            dest=ROOT/'sources/native_fit_receipts'/Path(name[len(REMOTE+'/work/'):]);dest.parent.mkdir(parents=True,exist_ok=True)
            with s.open(name,'rb') as f:dest.write_bytes(f.read())
        print('Collected current compact native completion results',flush=True)
    finally:s.close();c.close()

if __name__=='__main__':main()
