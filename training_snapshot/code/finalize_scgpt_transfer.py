"""Assemble only byte-verified official asset chunks; never accept a partial checkpoint."""
import hashlib,json,time
from pathlib import Path
F=Path(__file__).resolve().parents[1];root=F/'runtime/assets/scGPT_pan_cancer'
m=json.loads((root/'local_transfer_manifest.json').read_text());tmp=root/'best_model.assembled.pt';digest=hashlib.sha256()
with tmp.open('wb') as out:
 for name in m['parts']:
  data=(root/'transfer_chunks'/name).read_bytes();out.write(data);digest.update(data)
assert digest.hexdigest()==m['files']['best_model.pt']['sha256']
assert tmp.stat().st_size==m['files']['best_model.pt']['bytes']
for name in ['args.json','vocab.json']:assert hashlib.sha256((root/name).read_bytes()).hexdigest()==m['files'][name]['sha256']
assert json.loads((root/'args.json').read_text())['embsize']==512
# torch.load and native embedding validation remain separate acceptance steps.
tmp.replace(root/'best_model.pt')
receipt=dict(status='OFFICIAL_ASSETS_TRANSFERRED_SHA256_VERIFIED_NATIVE_EMBEDDING_REVIEW_PENDING',files=m['files'],official_folder=m['official_folder'],completed_unix=time.time(),transport='Official Google Drive downloaded on authorized local machine,chunked SSH upload; no substitute checkpoint',native_feature_smoke_passed=False)
(root/'local_transfer_verified.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
