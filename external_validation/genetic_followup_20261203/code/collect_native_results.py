"""Download new-root receipts and compact scored artifacts only."""
import argparse,json,stat
from pathlib import Path
from common import ROOT,REMOTE,connect,execute

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--score',action='store_true');args=ap.parse_args();client=connect();sftp=client.open_sftp();sftp.get_channel().settimeout(30)
    def copy_tree(remote,local):
        try:entries=sftp.listdir_attr(remote)
        except FileNotFoundError:return
        local.mkdir(parents=True,exist_ok=True)
        for item in entries:
            source=remote+'/'+item.filename;dest=local/item.filename
            if stat.S_ISDIR(item.st_mode):copy_tree(source,dest)
            elif item.filename.endswith(('.json','.csv','.npz','.json.gz')):
                with sftp.open(source,'rb') as f:data=f.read()
                dest.write_bytes(data)
    try:
        if args.score:print(execute(client,'/home/gja/最终版_Benchmark_运行环境/envs/vc_scnode/bin/python '+REMOTE+'/code/score_atlas.py'),flush=True)
        copy_tree(REMOTE+'/results',ROOT/'results');copy_tree(REMOTE+'/baselines',ROOT/'baselines')
        for name in ['atlas_baselines_ready.json','native_dispatch_status.json','native_runtime_compatibility.json','npu_isolated_dependency.json','hardware_npu_smi.txt','hardware_receipt.json','native_import_precheck.json','native_import_precheck_scDFM.json','npu_timm_overlay.json','dynamic_handoff_receipt.json','native_dispatch_v1_at_handoff.json','native_dynamic_process.json']:
            try:
                with sftp.open(REMOTE+'/sources/'+name,'rb') as f:data=f.read()
                (ROOT/'sources'/name).write_bytes(data)
            except FileNotFoundError:continue
        # Fit records and launch receipts are small and separate from checkpoints/cell-level RNA.
        command="find '"+REMOTE+"/work' -type f \\( -name fit.json -o -name backend_parity.json -o -name status.json \\) -print"
        paths=execute(client,command).splitlines();folder=ROOT/'sources/native_fit_receipts';folder.mkdir(exist_ok=True)
        for name in paths:
            if not name.startswith(REMOTE+'/work/'):continue
            relative=Path(name[len(REMOTE+'/work/'):]);dest=folder/relative;dest.parent.mkdir(parents=True,exist_ok=True)
            with sftp.open(name,'rb') as f:data=f.read()
            dest.write_bytes(data)
        print(json.dumps(dict(status='COLLECTED_CURRENT_NEW_ROOT_RESULTS',fit_receipt_files=len(paths))),flush=True)
    finally:sftp.close();client.close()

if __name__=='__main__':main()
