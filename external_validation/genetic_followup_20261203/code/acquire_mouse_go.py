"""Traceable native mouse GO terms; no human/mouse case conversion or outcome filtering."""
from datetime import datetime,timezone
import gzip,hashlib,json,pickle,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
TARGETS=['Trem2','Rraga','Flcn','Fasn','Olig2','Gfap','Clu','Dpp6','Tbk1','C9orf72','Cfap410','Stk39','Lrrk2','Ndufaf2','Sh3gl2','Srf','Rbfox3']

def main():
    urls=['https://release.geneontology.org/2026-08-05/annotations/gaf/MOUSE-mod.gaf.gz',
          'https://ftp.ebi.ac.uk/pub/databases/GO/goa/MOUSE/goa_mouse.gaf.gz']
    raw=ROOT/'raw/priors/mouse_annotation.gaf.gz';raw.parent.mkdir(parents=True,exist_ok=True);failures=[];url=None
    if not raw.exists():
        for source in urls:
            try:
                request=urllib.request.Request(source,headers={'User-Agent':'VirtualCell-BenchMaker/source-annotation'})
                with urllib.request.urlopen(request,timeout=30) as r:data=r.read()
                raw.write_bytes(data);url=source;break
            except Exception as e:failures.append(dict(url=source,error=repr(e)))
        assert url is not None,failures
        (raw.parent/'source_url.txt').write_text(url,encoding='utf-8')
    else:url=(raw.parent/'source_url.txt').read_text(encoding='utf-8')
    terms={g:set() for g in TARGETS};records=[];headers=[]
    with gzip.open(raw,'rt',encoding='utf-8') as handle:
        for line in handle:
            if line.startswith('!'):headers.append(line.rstrip());continue
            ar=line.rstrip('\n').split('\t')
            if len(ar)<15 or ar[2] not in terms or 'NOT' in ar[3].split('|') or not {'taxon:10090','NCBITaxon:10090'}.intersection(ar[12].split('|')):continue
            terms[ar[2]].add(ar[4]);records.append(dict(symbol=ar[2],database=ar[0],database_id=ar[1],GO_id=ar[4],relation=ar[3],evidence=ar[6],reference=ar[5]))
    output=ROOT/'assets/mouse_GO';output.mkdir(parents=True,exist_ok=True)
    with (output/'gene2go.pkl').open('wb') as f:pickle.dump({g:v for g,v in terms.items() if v},f)
    (output/'annotations.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    receipt=dict(source_url=url,source_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),headers=headers[:20],access_failures=failures,
                 supported_targets={g:len(v) for g,v in terms.items()},exact_mouse_symbols=True,human_case_conversion=False,
                 native_graph='Original GEARS get_GO_edge_list and GeneSimNetwork; only species-appropriate public GO input changes',
                 prepared_utc=datetime.now(timezone.utc).isoformat(),model_training_started=False)
    (output/'provenance.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');print(json.dumps(receipt))

if __name__=='__main__':main()
