"""Documented NCBI ESearch/EFetch metadata, not browser challenge interaction."""
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import requests

ROOT=Path(__file__).resolve().parents[1]

def main():
    folder=ROOT/'sources/GSE147247';search=folder/'sra_esearch.json';xml=folder/'sra_experiments.xml'
    if not search.exists():
        response=requests.get('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi',params={'db':'sra','term':'SRP253451','retmode':'json'},timeout=(8,20));response.raise_for_status();response.json();search.write_text(response.text,encoding='utf-8')
    ids=json.loads(search.read_text(encoding='utf-8'))['esearchresult']['idlist']
    if not xml.exists():
        response=requests.get('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi',params={'db':'sra','id':','.join(ids),'retmode':'xml'},timeout=(8,20));response.raise_for_status();ET.fromstring(response.content);xml.write_bytes(response.content)
    rows=[]
    for package in ET.parse(xml).getroot().findall('.//EXPERIMENT_PACKAGE'):
        experiment=package.find('EXPERIMENT');sample=experiment.attrib['alias']
        for run in package.findall('.//RUN_SET/RUN'):
            rows.append(dict(GSM=sample,title=package.findtext('.//SAMPLE/TITLE'),experiment=experiment.attrib['accession'],run=run.attrib['accession'],
                SRA_archive_bytes=int(run.attrib['size']),total_spots=int(run.attrib['total_spots']),total_bases=int(run.attrib['total_bases'])))
    with (folder/'raw_run_inventory.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    WT={f'GSM{i}' for i in range(4422565,4422570)};wildtype=[r for r in rows if r['GSM'] in WT];assert len(wildtype)==5
    result=dict(public_runs=len(rows),WT_runs=len(wildtype),WT_SRA_archive_bytes=sum(r['SRA_archive_bytes'] for r in wildtype),
        all_SRA_archive_bytes=sum(r['SRA_archive_bytes'] for r in rows),size_is_not_FASTQ_or_alignment_disk_usage=True,
        ready_spliced_unspliced_files=False,genuine_layers_require_new_raw_read_processing=True,
        source_xml_sha256=hashlib.sha256(xml.read_bytes()).hexdigest(),raw_read_download_started=False)
    (folder/'RegVelo_input_gap.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
