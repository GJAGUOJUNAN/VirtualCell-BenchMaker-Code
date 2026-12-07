"""Copy exact pre-existing budget configurations into the isolated follow-up."""
import hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    source=ROOT.parent/'protocol/design.json';design=json.loads(source.read_text(encoding='utf-8'))
    models=['GEARS','GPerturb','PerturbNet','Squidiff','State','scDFM','CellOracle'];records={}
    folder=ROOT/'protocol/frozen_configurations';folder.mkdir(parents=True,exist_ok=True)
    for model in models:
        row=design['inherited_configurations'][model];p=ROOT.parent/row['source'];assert hashlib.sha256(p.read_bytes()).hexdigest()==row['source_sha256']
        shutil.copyfile(p,folder/p.name);records[model]=row
    output=dict(original_design_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),inherited_configurations=records,training_budget_seconds=1800,
                seeds=[11017,22039,33071],new_HPO=False,advantage_rule=design['advantage_rule'],statistical_scope=design['statistical_scope'],
                cost_policy=design['costs'],model_scope='Six genetic models; native CellOracle for three documented TF targets if prior gate passes. RegVelo excluded: no real spliced/unspliced RNA.')
    target=ROOT/'protocol/inherited_design.json';assert not target.exists();target.write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='INHERITED_CONFIGURATIONS_LOCKED',models=models,seeds=output['seeds'])))

if __name__=='__main__':main()
