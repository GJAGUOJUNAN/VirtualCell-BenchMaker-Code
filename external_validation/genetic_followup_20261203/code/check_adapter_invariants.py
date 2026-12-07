"""Check inherited optimizer loops and animal grouping before model execution."""
import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1]

def digest(node):return hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
def main():
    records=[]
    for row in json.loads((ROOT/'adapters/provenance.json').read_text(encoding='utf-8')):
        original=ast.parse((REPO/row['frozen_source']).read_text(encoding='utf-8'));adapted=ast.parse((ROOT/'adapters'/row['file']).read_text(encoding='utf-8'))
        loops=[]
        for node in ast.walk(original):
            if not isinstance(node,ast.For):continue
            iterator=ast.unparse(node.iter)
            if isinstance(node.target,ast.Name) and node.target.id in ['epoch','step','ge','fe'] and iterator.startswith('range('):loops.append(node)
        hashes={digest(node) for node in ast.walk(adapted) if isinstance(node,ast.For)}
        assert all(digest(node) in hashes for node in loops),row['file']
        record=dict(model=row['model'],backend=row['backend'],unchanged_training_loops=len(loops),loop_sha256=[digest(n) for n in loops],pass_check=True)
        if row['model'] not in ['PerturbNet','CellOracle']:
            import numpy as np
            helpers=[n for n in ast.walk(adapted) if isinstance(n,ast.FunctionDef) and n.name=='external_query_prediction'];assert len(helpers)==1
            seen=[]
            def predictor(values,label):
                assert len(set(values[:,0]))==1,'Never combine different animals in a native cell set'
                seen.append((float(values[0,0]),str(label)));return values+int(label)
            def labeled(values,labels):return values+np.asarray(labels,dtype=np.float32)[:,None]
            scope={'np':np,'external_predict':predictor,'external_predict_labeled':labeled,'tr':{'genes':np.array(['g1','g2'])}};exec(compile(ast.Module(body=helpers,type_ignores=[]),'grouping_check','exec'),scope)
            data={'x':np.array([[1,2],[2,4],[1,6],[2,8]],dtype=np.float32),'mouse':np.array(['m1','m2','m1','m2'])}
            result=scope['external_query_prediction'](data,['1','3']);assert np.array_equal(result,np.array([data['x']+1,data['x']+3]))
            if row['model'] not in ['Squidiff','scDFM']:assert len(seen)==4
            record['animal_grouping_shape_and_original_order_pass']=True
        records.append(record)
    (ROOT/'sources/adapter_invariant_receipt.json').write_text(json.dumps(records,indent=2),encoding='utf-8');print(json.dumps(dict(adapters=len(records),all_pass=True,real_model_fitting=False)))

if __name__=='__main__':main()
