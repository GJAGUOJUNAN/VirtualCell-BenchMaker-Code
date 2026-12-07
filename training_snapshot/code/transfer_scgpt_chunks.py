import hashlib,json,subprocess,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];local=F/'runtime/assets/scGPT_pan_cancer';remote='/data/gja/最终版_Benchmark/reports/15_Fair_Model_Comparison/runtime/assets/scGPT_pan_cancer'
log=local/'transfer_log.jsonl'
def run(args):
 for attempt in range(12):
  r=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=90)
  if r.returncode==0:return r
  with log.open('a',encoding='utf-8') as h:h.write(json.dumps(dict(command=args[0],attempt=attempt,error=r.stderr[-500:]))+'\n')
  time.sleep(2)
 raise RuntimeError(r.stderr)
run(['ssh','-o','ConnectTimeout=15','huawei-pcos','mkdir -p '+remote+'/transfer_chunks'])
source=local/'best_model.pt';parts=[]
with source.open('rb') as h:
 i=0
 while data:=h.read(4*1024*1024):
  name='chunk_'+str(i).zfill(3);p=local/name;p.write_bytes(data);digest=hashlib.sha256(data).hexdigest();target=remote+'/transfer_chunks/'+name
  check=run(['ssh','-o','ConnectTimeout=15','huawei-pcos','sha256sum '+target+' 2>/dev/null || true'])
  if not check.stdout.startswith(digest):run(['scp','-o','ConnectTimeout=15',str(p),'huawei-pcos:'+target])
  parts.append(name);i+=1
  print('CHUNK_UPLOADED',i,flush=True)
for name in ['args.json','vocab.json']:run(['scp','-o','ConnectTimeout=15',str(local/name),'huawei-pcos:'+remote+'/'+name])
manifest=dict(files={n:dict(bytes=(local/n).stat().st_size,sha256=hashlib.sha256((local/n).read_bytes()).hexdigest()) for n in ['args.json','vocab.json','best_model.pt']},parts=parts,official_folder='https://drive.google.com/drive/folders/13QzLHilYUd0v3HTwa_9n4G4yEF-hdkqa')
p=local/'local_transfer_manifest.json';p.write_text(json.dumps(manifest,indent=2));run(['scp',str(p),'huawei-pcos:'+remote+'/local_transfer_manifest.json']);print('ALL_CHUNKS_UPLOADED',flush=True)
