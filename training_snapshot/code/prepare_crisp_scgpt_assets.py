"""Download official frozen scGPT cancer assets for CRISP; detached and resumable."""
import hashlib,json,os,subprocess,time,traceback
from pathlib import Path
F=Path(__file__).resolve().parents[1];out=F/'runtime/assets/scGPT_pan_cancer';out.mkdir(parents=True,exist_ok=True);repo=F/'runtime/repos/scGPT';repo.parent.mkdir(parents=True,exist_ok=True);state=dict(pid=os.getpid(),status='OFFICIAL_ASSET_DOWNLOAD_RUNNING',official_readme='https://github.com/bowang-lab/scGPT/blob/main/README.md',official_folder='https://drive.google.com/drive/folders/13QzLHilYUd0v3HTwa_9n4G4yEF-hdkqa',CRISP_native_source='CRISP/data/sciplex_dataprocess.ipynb explicitly recommends cancer checkpoint',started_unix=time.time())
def save():
 p=out/'download_status.json.tmp';p.write_text(json.dumps(state,indent=2));p.replace(out/'download_status.json')
save()
try:
 if not (repo/'.git').exists():subprocess.run(['git','clone','--depth','1','https://github.com/bowang-lab/scGPT.git',str(repo)],check=True)
 commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip();state['official_source_commit']=commit;save()
 py=str(F/'runtime/envs/npu_py310/bin/python');subprocess.run([py,'-m','gdown','--folder',state['official_folder'],'-O',str(out),'--remaining-ok'],check=True)
 files={p.name:dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in out.rglob('*') if p.is_file() and p.name!='download_status.json'};state.update(status='OFFICIAL_ASSETS_DOWNLOADED_REQUIRES_CHECKPOINT_AND_NATIVE_PREPROCESSING_REVIEW',files=files,completed_unix=time.time());save()
except Exception:state.update(status='DOWNLOAD_REQUIRES_CONTINUATION',error=traceback.format_exc());save();raise
