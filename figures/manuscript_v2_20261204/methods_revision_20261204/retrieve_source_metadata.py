"""Fetch small public accession metadata only; never download or modify matrices."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.request, json, hashlib
OUT=Path(__file__).resolve().parent
ACCESSIONS=['GSE206741','GSE190149','GSE148842','GSE133344','GSE140802','GSE146194','GSE106340','GSE115943','GSM4150378','GSE139944','GSE256008']

def retrieve(acc):
    url=f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=self&view=full&form=text'
    try:
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'VirtualCellMethodsReview/1.0'}),timeout=20) as response:
            content=response.read(200000)
        text=content.decode('utf-8')
        if '^SERIES' not in text and '^SAMPLE' not in text:
            raise ValueError('Accession metadata not returned')
        fields={}
        for line in text.splitlines():
            if line.startswith(('!Series_title =','!Series_pubmed_id =','!Series_relation =','!Sample_title =','!Sample_organism_ch1 =','!Sample_source_name_ch1 =','!Sample_characteristics_ch1 =','!Sample_series_id =')):
                k,v=line.split(' = ',1); fields.setdefault(k[1:],[]).append(v)
        # Keep only factual identifying fields, not long submitter summaries.
        record=dict(accession=acc,url=url,accessed_client_date='2026-12-04',status='METADATA_RETRIEVED',fields=fields,
                    response_sha256=hashlib.sha256(content).hexdigest(),scope='Accession metadata; processed-file crosswalk is separate')
    except Exception as exc:
        record=dict(accession=acc,url=url,accessed_client_date='2026-12-04',status='NOT_RETRIEVED',error=str(exc))
    return record

def retrieve_other(item):
    key,url=item
    try:
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'VirtualCellMethodsReview/1.0'}),timeout=20) as response:
            content=response.read(2000000)
        text=content.decode('utf-8'); fields={}
        if key.startswith('E-MTAB'):
            data=json.loads(text)
            fields['attributes']=data.get('attributes',[])
            fields['section_attributes']=data.get('section',{}).get('attributes',[])
        elif key.startswith('figshare'):
            data=json.loads(text)
            fields={k:data.get(k) for k in ['title','doi','url','resource_doi','resource_title','related_materials']}
        elif key.startswith('Zenodo'):
            data=json.loads(text)
            fields={k:data.get('metadata',{}).get(k) for k in ['title','doi','related_identifiers']}
        else:
            # A short original-author README is used only for title/accession leads.
            fields['readme']=text
        return dict(accession=key,url=url,accessed_client_date='2026-12-04',status='METADATA_RETRIEVED',fields=fields,
                    response_sha256=hashlib.sha256(content).hexdigest(),scope='Official source metadata; no processed-file identity certification')
    except Exception as exc:
        return dict(accession=key,url=url,accessed_client_date='2026-12-04',status='NOT_RETRIEVED',error=str(exc))

def main():
    with ThreadPoolExecutor(max_workers=3) as executor:
        records=list(executor.map(retrieve,ACCESSIONS))
    (OUT/'public_accession_metadata.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    for x in records: print(x['accession'],x['status'],json.dumps(x.get('fields',{}),ensure_ascii=False))
    other=[(x,'https://www.ebi.ac.uk/biostudies/api/v1/studies/'+x) for x in ['E-MTAB-6754','E-MTAB-7325','E-MTAB-7324']]
    other += [('figshare26491588','https://api.figshare.com/v2/articles/26491588'),
              ('Zenodo3625024','https://zenodo.org/api/records/3625024'),
              ('Tahoe-100M','https://huggingface.co/datasets/tahoebio/Tahoe-100M/raw/main/README.md')]
    with ThreadPoolExecutor(max_workers=3) as executor:
        more=list(executor.map(retrieve_other,other))
    (OUT/'public_nonGEO_metadata.json').write_text(json.dumps(more,ensure_ascii=False,indent=2),encoding='utf-8')
    for x in more:print(x['accession'],x['status'],json.dumps(x.get('fields',{}),ensure_ascii=False)[:2500])

if __name__=='__main__':main()
