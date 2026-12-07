"""Official public GEO metadata only; no model training or phenotype selection."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import gzip,hashlib,json,re,time
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
ACCESSIONS=['GSE147247','GSE294340','GSE162364','GSE306429','GSE142465']

def fetch(acc):
    base='https://ftp.ncbi.nlm.nih.gov/geo/series/'+acc[:-3]+'nnn/'+acc
    folder=ROOT/'sources'/acc;folder.mkdir(parents=True,exist_ok=True);receipt=[]
    for kind,url in [('soft',base+'/soft/'+acc+'_family.soft.gz'),('supplementary',base+'/suppl/')]:
        target=folder/('family.soft.gz' if kind=='soft' else 'supplementary.html')
        if not target.exists():
            for attempt in range(3):
                try:
                    with requests.get(url,stream=True,timeout=(8,20)) as response:
                        response.raise_for_status();chunks=[];n=0
                        for chunk in response.iter_content(65536):
                            n+=len(chunk);assert n<30*1024**2,'Metadata download bound';chunks.append(chunk)
                        payload=b''.join(chunks)
                    target.write_bytes(payload);break
                except Exception:
                    if attempt==2:raise
                    time.sleep(attempt+1)
        receipt.append(dict(kind=kind,url=url,bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    text=gzip.decompress((folder/'family.soft.gz').read_bytes()).decode('utf-8',errors='replace')
    series={};samples=[];sample=None
    keep=['title','source_name_ch1','organism_ch1','characteristics_ch1','treatment_protocol_ch1','growth_protocol_ch1','extract_protocol_ch1','data_processing','library_strategy','library_source','library_selection','supplementary_file','relation','description','channel_count']
    for line in text.splitlines():
        if line.startswith('^SAMPLE = '):sample=dict(accession=line.split(' = ',1)[1]);samples.append(sample)
        elif line.startswith('^'):sample=None
        elif line.startswith('!Series_') and ' = ' in line:
            key,value=line.split(' = ',1);series.setdefault(key.removeprefix('!Series_'),[]).append(value)
        elif sample is not None and line.startswith('!Sample_') and ' = ' in line:
            key,value=line.split(' = ',1);key=key.removeprefix('!Sample_')
            if key in keep:sample.setdefault(key,[]).append(value)
    result=dict(accession=acc,series=series,samples=samples,source_files=receipt,accessed_utc=datetime.now(timezone.utc).isoformat(),model_training_started=False)
    (folder/'metadata.json').write_text(json.dumps(result,indent=2),encoding='utf-8');return result

def main():
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(fetch,acc) for acc in ACCESSIONS]):
            data=future.result();s=data['series'];print(json.dumps(dict(accession=data['accession'],title=s.get('title'),summary=s.get('summary'),design=s.get('overall_design'),samples=len(data['samples']),pubmed=s.get('pubmed_id'),supplementary=s.get('supplementary_file'))),flush=True)

if __name__=='__main__':main()
