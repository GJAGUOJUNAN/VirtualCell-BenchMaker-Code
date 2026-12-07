"""Check identity alignment of metadata rows and complete RNA row endpoint; no model scoring."""
import json,sys,urllib.parse,urllib.request
from pathlib import Path
from inspect_atlas_coverage import ROOT,HTTPFile
sys.path.insert(0,str(ROOT/'runtime/analysis_deps'))
import pyarrow.parquet as pq

def main():
    api=json.loads((ROOT/'sources/atlas_api.json').read_text(encoding='utf-8'));revision=api['sha']
    tree=json.loads((ROOT/'sources/atlas_metadata_tree.json').read_text(encoding='utf-8'));size=next(r['size'] for r in tree if r['path']=='metadata/all_obs.parquet')
    file=pq.ParquetFile(HTTPFile(f'https://huggingface.co/datasets/perturbai/wholebrain_crispr_atlas/resolve/{revision}/metadata/all_obs.parquet',size))
    schema=file.schema_arrow.names;print(json.dumps(dict(metadata_rows=file.metadata.num_rows,schema=schema)),flush=True)
    idcol='cell_id' if 'cell_id' in schema else '__index_level_0__'
    records=[]
    for position in [0,123456,6000000]:
        start=0
        for group in range(file.num_row_groups):
            size=file.metadata.row_group(group).num_rows
            if start+size>position:break
            start+=size
        table=file.read_row_group(group,columns=[idcol,'source'],use_threads=False)
        expected=table.slice(position-start,1).to_pylist()[0]
        url='https://datasets-server.huggingface.co/rows?'+urllib.parse.urlencode(dict(dataset='perturbai/wholebrain_crispr_atlas',config='default',split='train',offset=position,length=1))
        try:
            with urllib.request.urlopen(url,timeout=30) as response:data=json.loads(response.read(3000000))
            row=data['rows'][0]['row'];values=row['expressions']
            result=dict(position=position,metadata_id=expected[idcol],RNA_id=row['cell_id'],metadata_source=expected['source'],RNA_source=row['source'],
                        identities_match=expected[idcol]==row['cell_id'],integer_counts=all(float(x).is_integer() and x>=0 for x in values),
                        RNA_total_matches_metadata=sum(values)==row['num_rna_umi'],num_rows_total=data.get('num_rows_total'),partial=data.get('partial'))
        except Exception as e:result=dict(position=position,error=repr(e))
        records.append(result);print(json.dumps(result),flush=True)
    receipt=dict(status='IDENTITY_GATE_PASS' if all(r.get('identities_match') and r.get('integer_counts') and r.get('RNA_total_matches_metadata') for r in records) else 'IDENTITY_GATE_NOT_PASSED',
                 revision=revision,metadata_rows=file.metadata.num_rows,index_field=idcol,records=records,model_training_started=False)
    (ROOT/'sources/atlas_RNA_row_identity_gate.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');print(json.dumps(receipt),flush=True)

if __name__=='__main__':main()
