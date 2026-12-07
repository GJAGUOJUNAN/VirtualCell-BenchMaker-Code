"""Mechanical input/identity adapters; keep inherited native optimization/math."""
import ast
import json
from common import ROOT,REPO,sha,write

def change(text,before,after):
    assert text.count(before)==1,(before[:100],text.count(before))
    return text.replace(before,after)

def main():
    folder=ROOT/'adapters';folder.mkdir(exist_ok=True);provenance=[]
    source=REPO/'training_snapshot/code/celloracle_native_trial_v2.py';text=source.read_text(encoding='utf-8')
    text=change(text,"choices=['D055','D060'],required=True","required=True")
    start=text.index("  if a.dataset=='D060':");stop=text.index('  ids=np.flatnonzero',start)
    text=text[:start]+"  tr=read(panel['CellOracle_native_train']);q=read(panel['CellOracle_native_query']);prior=Path(panel['CellOracle_prior']);targets=['Tcf4']\n"+text[stop:]
    text=change(text,"   pred=predict(x,tr['cell_id'][ids]);vm=", "   vq=read(panel['validation_query_native']);pred=predict(vq['x'],vq['cell_id']);vm=")
    text=change(text,"query_control=frozen_q['x'])","query_control=frozen_q['x'],query_cell_id=frozen_q['cell_id'],query_unit=frozen_q['unit'])")
    old="limits='Native CPU CellOracle; same curated priors and accepted expanded D060 input/projection. Frozen KO validation RNA evaluates only. WT/KO batch confounding D055 and same-library D060 limits retained; input information differs across native models.'"
    new="limits='GSE147247 long-Tcf4-isoform disruption, not all-isoform gene deletion. Native Tcf4=0 is a disclosed functional approximation. Complete sample-suffix blocks separate training/validation/test; numeric suffix does not establish verified sibling pairing. Official mm10 promoter motif prior; training-WT-selected1000 inputs and256 outputs. No genuine U/S or independent-litter claim.'"
    text=change(text,old,new);compile(text,str(source),'exec');target=folder/'CellOracle_cpu.py';target.write_text(text,encoding='utf-8',newline='\n')
    provenance.append(dict(model='CellOracle',frozen_source=str(source.relative_to(REPO)),frozen_sha256=sha(source),adapted_sha256=sha(target),changes='New real RNA/prior paths, held-out validation WT query, explicit query identities and source scope; original native ridge/PCA/imputation/propagation retained'))
    source=REPO/'training_snapshot/code/map_native_cpu_trial_v10.py';text=source.read_text(encoding='utf-8')
    start=text.index("  chemfile=R/(");stop=text.index('  all_conditions=',start)
    text=text[:start]+"  chemfile=F/'sources/chemical_embedding_provenance.json';chemicals=json.loads(chemfile.read_text());smiles={x['compound'].lower():x['embedding_smiles'] for x in chemicals}\n  def compounds(s):return [str(s)]\n"+text[stop:]
    text=change(text,"query_control=q['x'])","query_control=q['x'],query_cell_id=q['cell_id'],query_unit=q['unit'])")
    compile(text,str(source),'exec');target=folder/'MAP_cpu.py';target.write_text(text,encoding='utf-8',newline='\n')
    # Native full100-epoch optimization loop must remain byte-identical in the AST.
    def loop(src):
        tree=ast.parse(src);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        return next(n for n in ast.walk(fn) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='epoch')
    assert ast.dump(loop(source.read_text(encoding='utf-8')),include_attributes=False)==ast.dump(loop(text),include_attributes=False)
    provenance.append(dict(model='MAP',frozen_source=str(source.relative_to(REPO)),frozen_sha256=sha(source),adapted_sha256=sha(target),native_training_loop_AST_identical=True,changes='Only real compound labels to existing exact-graph SMILES and explicit query identity output; original pretrained SE/KG, full architecture/loss/optimizer/scheduler/sampler/budget retained'))
    write(folder/'provenance.json',provenance);print(json.dumps(provenance),flush=True)

if __name__=='__main__':main()
