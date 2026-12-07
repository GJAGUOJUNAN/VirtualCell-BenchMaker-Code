"""Actual mouse GO annotations and public mm10 promoter motifs; no outcome fitting."""
import gzip,hashlib,json,pickle,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    targets=json.loads((ROOT/'protocol/Atlas2026_cohort.json').read_text(encoding='utf-8'))['targets']
    raw=ROOT/'raw/priors/mouse_annotation.gaf.gz';terms={g:set() for g in targets};records=[]
    with gzip.open(raw,'rt',encoding='utf-8') as f:
        for line in f:
            if line.startswith('!'):continue
            a=line.rstrip('\n').split('\t')
            if len(a)<15 or a[2] not in terms or 'NOT' in a[3].split('|') or not {'taxon:10090','NCBITaxon:10090'}.intersection(a[12].split('|')):continue
            terms[a[2]].add(a[4]);records.append(dict(symbol=a[2],GO_id=a[4],relation=a[3],evidence=a[6],reference=a[5]))
    folder=ROOT/'assets/Atlas2026';folder.mkdir(parents=True,exist_ok=True)
    assert all(terms.values()),{g:len(t) for g,t in terms.items()}
    with (folder/'gene2go.pkl').open('wb') as f:pickle.dump(terms,f)
    receipt=dict(source_url=(raw.parent/'source_url.txt').read_text(encoding='utf-8'),source_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                 exact_mouse_symbols=True,human_case_conversion=False,target_terms={g:len(t) for g,t in terms.items()},records=records,
                 native_math='Original GEARS graph similarity and model unchanged',created_utc=datetime.now(timezone.utc).isoformat())
    (folder/'GO_provenance.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='ATLAS_MOUSE_GO_READY',target_terms=receipt['target_terms'])),flush=True)
    inventory=ROOT/'sources/Panel_Inventory.json'
    if not inventory.exists():return
    import numpy as np
    sys.path.insert(0,str(ROOT/'runtime/analysis_deps'))
    import pyarrow.parquet as pq
    panel=json.loads(inventory.read_text(encoding='utf-8'))[0]
    with np.load(panel['roles']['train']['path'],allow_pickle=False) as z:genes=list(map(str,z['genes']))
    source=ROOT/'raw/priors/celloracle_mm10.parquet';data=pq.read_table(source).to_pandas()
    regulators=[g for g in genes if g in data.columns and g not in ['gene_short_name','peak_id']]
    tf={g:set() for g in genes}
    for gene,part in data[data['gene_short_name'].isin(genes)].groupby('gene_short_name'):
        tf[gene].update(r for r in regulators if bool((part[r]>0).any()))
    tf={g:sorted(v) for g,v in tf.items() if v};TFs=[t for t in ['Maf','Lhx3','Myod1'] if any(t in rs for rs in tf.values())]
    (folder/'TFdict.json').write_text(json.dumps(tf,indent=2),encoding='utf-8')
    prior_receipt=dict(source_url='https://raw.githubusercontent.com/morris-lab/CellOracle/master/celloracle/data/promoter_base_GRN/mm10_TFinfo_dataframe_gimmemotifsv5_fpr2_threshold_10_20210630.parquet',
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),native_prior_version='mm10_gimmemotifsv5_fpr2',
        measured_regulators=regulators,output_gene_count=len(genes),supported_TF_targets=TFs,planned_TF_targets=['Maf','Lhx3','Myod1'],
        missing_TF_targets=sorted(set(['Maf','Lhx3','Myod1'])-set(TFs)),edges=sum(map(len,tf.values())),test_expression_used=False)
    (folder/'CellOracle_provenance.json').write_text(json.dumps(prior_receipt,indent=2),encoding='utf-8')
    print(json.dumps(prior_receipt),flush=True)

if __name__=='__main__':main()
