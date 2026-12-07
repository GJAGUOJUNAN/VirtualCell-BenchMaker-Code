"""Deploy exact derived panels and priors, rewrite paths only, verify remote hashes."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,time
from pathlib import Path
from common import ROOT,REMOTE,connect,execute

def upload(name):
    source=ROOT/name;payload=source.read_bytes();target=REMOTE+'/'+Path(name).as_posix()
    if len(payload)>4*1024*1024:
        # Independent acknowledged SFTP segments keep a single large count file
        # from occupying one slow channel after the smaller files have finished.
        def segment(row):
            index,part=row;client=connect();sftp=client.open_sftp();sftp.get_channel().settimeout(30)
            try:
                parent=REMOTE
                for item in Path(name).parts[:-1]:
                    parent+='/'+item
                    try:sftp.stat(parent)
                    except FileNotFoundError:
                        try:sftp.mkdir(parent)
                        except OSError:sftp.stat(parent)
                with sftp.open(target+'.segment_'+str(index),'wb') as stream:
                    stream.set_pipelined(False)
                    for position in range(0,len(part),1024):stream.write(part[position:position+1024])
            finally:sftp.close();client.close()
        width=(len(payload)+3)//4;parts=[payload[i:i+width] for i in range(0,len(payload),width)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for future in as_completed([pool.submit(segment,row) for row in enumerate(parts)]):future.result()
        client=connect()
        try:
            program="from pathlib import Path;import hashlib;p=Path("+repr(target)+");parts=[Path(str(p)+'.segment_'+str(i)).read_bytes() for i in range("+str(len(parts))+ ")];data=b''.join(parts);assert hashlib.sha256(data).hexdigest()=="+repr(hashlib.sha256(payload).hexdigest())+";tmp=Path(str(p)+'.uploading');tmp.write_bytes(data);tmp.replace(p)"
            execute(client,'python3 -c '+__import__('shlex').quote(program))
        finally:client.close()
        return dict(file=name,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest(),acknowledged_parallel_segments=len(parts))
    for attempt in range(3):
        client=connect();sftp=client.open_sftp();sftp.get_channel().settimeout(30)
        try:
            parent=REMOTE
            for part in Path(name).parts[:-1]:
                parent+='/'+part
                try:sftp.stat(parent)
                except FileNotFoundError:sftp.mkdir(parent)
            with sftp.open(target+'.uploading','wb') as stream:
                stream.set_pipelined(False)
                for position in range(0,len(payload),1024):stream.write(payload[position:position+1024])
            sftp.posix_rename(target+'.uploading',target)
            return dict(file=name,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())
        except Exception:
            if attempt==2:raise
            time.sleep(attempt+1)
        finally:sftp.close();client.close()

def main():
    assert json.loads((ROOT/'sources/atlas_panel_receipt.json').read_text(encoding='utf-8'))['status']=='FROZEN_ATLAS_PANELS_READY'
    inventory=json.loads((ROOT/'sources/Panel_Inventory.json').read_text(encoding='utf-8'))
    for panel in inventory:
        for value in panel['roles'].values():value['path']=REMOTE+'/'+Path(value['path']).resolve().relative_to(ROOT.resolve()).as_posix()
        panel['native_counts']=REMOTE+'/'+Path(panel['native_counts']).resolve().relative_to(ROOT.resolve()).as_posix()
        panel['mouse_GO_prior']=REMOTE+'/assets/Atlas2026/gene2go.pkl';panel['CellOracle_prior']=REMOTE+'/assets/Atlas2026/TFdict.json'
    # Preserve the local paths; upload an intentionally path-only deployment copy.
    deployed=ROOT/'sources/Remote_Panel_Inventory.json';deployed.write_text(json.dumps(inventory,indent=2),encoding='utf-8')
    files=[]
    for dirname in ['panels/Atlas2026','runtime/native_counts/EVG_Atlas2026_B2','assets/Atlas2026','protocol/frozen_configurations']:
        files += [p.relative_to(ROOT).as_posix() for p in (ROOT/dirname).iterdir() if p.is_file()]
    files+=['protocol/inherited_design.json','protocol/Atlas2026_cohort.json','protocol/Atlas2026_selected_cells.csv',
        'sources/Remote_Panel_Inventory.json','sources/atlas_panel_receipt.json','code/fit_atlas_baselines.py',
        'code/prepare_runtime.py','code/run_native_models.py','code/launch_stage.py','code/score_atlas.py',
        'protocol/inference_execution.json','protocol/budget_accounting.json']
    files += [p.relative_to(ROOT).as_posix() for p in (ROOT/'adapters').iterdir() if p.is_file() and p.suffix in ['.py','.json']]
    files=sorted(set(files))
    receipts=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(upload,name) for name in files]):
            row=future.result();receipts.append(row);print(json.dumps(row),flush=True)
    receipt=ROOT/'sources/deployment_hashes.json';receipt.write_text(json.dumps(receipts,indent=2),encoding='utf-8');upload('sources/deployment_hashes.json')
    client=connect()
    try:
        command="python3 -c "+__import__('shlex').quote("import json,hashlib,pathlib,shutil;root=pathlib.Path('"+REMOTE+"');rows=json.loads((root/'sources/deployment_hashes.json').read_text());assert all(hashlib.sha256((root/r['file']).read_bytes()).hexdigest()==r['sha256'] for r in rows);shutil.copyfile(root/'sources/Remote_Panel_Inventory.json',root/'sources/Panel_Inventory.json');print('DEPLOYED_HASHES_VERIFIED',len(rows))")
        print(execute(client,command),flush=True)
        print(execute(client,'python3 '+REMOTE+'/code/prepare_runtime.py'),flush=True)
    finally:client.close()

if __name__=='__main__':main()
