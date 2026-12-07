"""Attach official accession metadata without silently certifying file-to-study identity."""
from pathlib import Path
import json
import pandas as pd
OUT=Path(__file__).resolve().parent

def main():
    geo={x['accession']:x for x in json.loads((OUT/'public_accession_metadata.json').read_text(encoding='utf-8'))}
    other={x['accession']:x for x in json.loads((OUT/'public_nonGEO_metadata.json').read_text(encoding='utf-8'))}
    ids={'D007':'GSE206741','D008':'GSE190149','D012':'GSE148842','D036':'GSE133344','D045':'GSE146194','D027':'GSE140802','D046':'GSE106340','D048':'GSE139944','D060':'GSE256008',
         'D029':'figshare26491588','D015':'E-MTAB-6754','D055':'E-MTAB-7325','D065':'Zenodo3625024'}
    tissues={'D007':'Exact panel cell-line annotation not recovered in current metadata subset',
             'D008':'Drosophila embryo developmental panel','D012':'Glioblastoma patient tissue panel',
             'D015':'Mouse subset of multi-species bone-marrow mononuclear phagocyte study',
             'D027':'Hematopoietic differentiation panel','D029':'LUHMES cell-line panel; original study crosswalk incomplete',
             'D036':'Genetic perturbation cell-line panel; exact cell annotation must be checked in processed source',
             'D045':'Genetic perturbation processed cell-line panel; study/accession crosswalk unresolved',
             'D046':'Reprogramming panel; precise source cell annotation not independently reconstructed',
             'D048':'MCF7 subset of A549/MCF7/K562 source sample',
             'D054':'Human cancer cell-line perturbation panel; retained shard is not the full atlas',
             'D055':'Mouse chimeric embryo E8.5 Tal1-KO; source control embryos E7.5/E8.5',
             'D059':'Zebrafish embryo developmental panel','D060':'Zebrafish cranial neural crest perturbation panel',
             'D065':'Human iPSC differentiation toward definitive endoderm'}
    df=pd.read_csv(OUT/'dataset_sources_15.csv',keep_default_na=False)
    df=df.rename(columns={'donor_count':'source_manifest_donor_count_field'})
    for i,row in df.iterrows():
        d=row.dataset;df.loc[i,'tissue_or_celltype_evidence']=tissues[d]
        df.loc[i,'independent_biological_n_status']='See unit-level evidence; recorded donor_count=0/unknown is not biological n=0'
        df.loc[i,'processed_file_crosswalk_status']='Panel source and role hashes retained; accession-to-file identity not universally certified'
        if d in ids:
            record=geo.get(ids[d],other.get(ids[d]));fields=record['fields']
            title=fields.get('Series_title',[None])[0] or fields.get('title')
            if not title:
                title=next((a['value'] for a in fields.get('attributes',[]) if a['name']=='Title'),'')
            df.loc[i,'official_accession_title']=title
            df.loc[i,'source_landing_url']=record['url']
            pmids=fields.get('Series_pubmed_id',[])
            df.loc[i,'linked_pubmed_urls']='|'.join('https://pubmed.ncbi.nlm.nih.gov/'+p+'/' for p in pmids)
            df.loc[i,'linked_reference_doi']=fields.get('doi') or ''
        if d=='D048':df.loc[i,'source_landing_url']='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378'
        if d=='D045':df.loc[i,'processed_file_crosswalk_status']='UNRESOLVED: accession is a registry lead; do not equate processed replogle.h5ad with a specific genome-wide study'
        if d=='D029':df.loc[i,'processed_file_crosswalk_status']='Processed GPerturb data release identified; primary LUHMES experimental accession/reference not fully closed'
        if d=='D054':
            df.loc[i,'official_accession_title']='Tahoe-100M (official data release)'
            df.loc[i,'source_landing_url']='https://huggingface.co/datasets/tahoebio/Tahoe-100M'
            df.loc[i,'linked_reference_doi']='10.1101/2025.02.20.639398'
            df.loc[i,'additional_primary_source']='https://www.tahoelabs.ai/news/open-sourcing-tahoe-100m'
        if d=='D059':
            df.loc[i,'official_accession_title']='Single-cell reconstruction of developmental trajectories during zebrafish embryogenesis'
            df.loc[i,'source_landing_url']='https://singlecell.broadinstitute.org/single_cell/study/SCP162'
            df.loc[i,'linked_reference_doi']='10.1126/science.aar3131'
            df.loc[i,'linked_pubmed_urls']='https://pubmed.ncbi.nlm.nih.gov/29700225/'
            df.loc[i,'additional_primary_source']='https://schierlab.biozentrum.unibas.ch/urd'
        if d=='D015':df.loc[i,'linked_reference_doi']='10.1038/s41586-018-0657-2'
    df.to_csv(OUT/'dataset_sources_15.csv',index=False,encoding='utf-8-sig')
    print('Official accession titles/links added; unresolved file crosswalks and QC counts retained.')

if __name__=='__main__':main()
