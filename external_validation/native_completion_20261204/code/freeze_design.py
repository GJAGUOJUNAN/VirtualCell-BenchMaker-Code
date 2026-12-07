"""Freeze eligibility-based sampling/splits before any new native fit or score."""
from datetime import datetime,timezone
import hashlib
import json
from common import ROOT,REPO,CHECK,sha,write

def main():
    output=ROOT/'protocol/design.json'
    if output.exists():print('Existing design retained');return
    old=json.loads((REPO/'external_validation/protocol/design.json').read_text(encoding='utf-8'))
    lines=sorted(['A375','A549','HA1E','PC3'],key=lambda x:hashlib.sha256(('GSE306429|'+x).encode()).hexdigest())
    groups=['1','2','4','5']
    design=dict(created_utc=datetime.now(timezone.utc).isoformat(),
        user_authorization='Continue feasible native external validations; keep infeasible items for user review',
        seeds=[11017,22039,33071],new_HPO=False,training_budget_seconds=1800,
        inherited_configurations={m:old['inherited_configurations'][m] for m in ['CellOracle','MAP']},
        sample_selection='SHA256 accession|sample/plate|condition|source row, independent of RNA response and model outcomes',
        CellOracle=dict(dataset='GSE147247',TF='Tcf4',source_genotype='Disruption of long TCF4 isoform; not deletion of every TCF4 isoform',
            native_intervention='Original CellOracle Tcf4=0 GRN intervention; functional approximation to this isoform-disruption experiment, disclosed with results',
            test_blocks=groups,validation_block={g:groups[(i+1)%4] for i,g in enumerate(groups)},
            blocks='Numeric sample suffix jointly blocked across WT/KO; conservative possible litter/batch blocking, not a claim of verified sibling pairs',
            independent_unit='Sample-specific embryonic cortex library; no independent-litter claim',
            cells_per_sample=96,native_input_genes=1000,output_genes=256,
            gene_selection='WT training variance only; Tcf4 reserved in native inputs; no test differential expression',
            normalization='Preserve source fractional log expression only after verifying each expm1-column sum=10000; integer source matrices normalized log1p(10000*UMI/full-source-library sum). No reconstructed or rounded UMI counts',
            prior_url=json.loads((CHECK/'sources/native_assets/celloracle_mm10.parquet.source.json').read_text(encoding='utf-8'))['url'],
            prior_sha256=sha(CHECK/'sources/native_assets/celloracle_mm10.parquet')),
        MAP=dict(dataset='GSE306429',cell_lines_in_hash_order=lines,test_cell_lines=lines,
            validation_cell_line={g:lines[(i+1)%4] for i,g in enumerate(lines)},
            independent_unit='Culture plate; paired GEX/ADT modalities and multiple wells are not extra independent plates',
            plate_scope='ILD1 two replicate plates per cell line; outer holdout by complete cell line, hence no plate or culture split across roles',
            compounds=['belinostat','panobinostat'],dose_uM=dict(belinostat=.1,panobinostat=.01),timepoint_hr=24,
            compound_selection='Both compounds have existing exact-graph source-traceable molecular structures and occur in all8 plates; no selection using response or scores',
            cells_per_plate_condition=32,native_input_genes=256,output_genes=256,
            gene_selection='Training variance only, exact native human vocabulary; no ortholog inference',
            endpoint='Known compounds in held-out cell-line/culture contexts, not an unseen-drug claim',
            normalization='log1p(10000*true UMI/full-source-library sum)',
            gene_vocabulary_sha256=sha(CHECK/'sources/native_assets/MAP_official_gene_vocabulary.json'),
            molecular_provenance_sha256=sha(CHECK/'sources/native_assets/chemical_embedding_provenance.json')),
        baselines=dict(names=['no_change','training_condition_mean','query_anchored_mean_response','ridge_response_alpha10'],
            selection='Minimum equal biological-unit/condition MSE on independent validation block only',
            ridge_alpha=10,CellOracle_unpaired_training='Every KO training sample uses the grand WT training anchor; no invented individual WT/KO pairing'),
        scoring='Equal test biological-unit/condition/gene mean squared error; fold errors aggregated across held-out units, then100*(1-model_MSE/baseline_MSE). Three seeds are computational repeats.',
        numerical_rule='All3 aggregate seed gains>1percent, alongside each held-out biological-unit effect',
        cost='Record native train, validation, inference, launch-to-exit elapsed time and actual parent RSS; no invented GPU/energy/price records',
        RegVelo='No ready genuine S/U layers verified in candidate processed files; keep pending input reconstruction and provenance review',
        original_546_snapshot_modified=False,prior_external_123_scores_modified=False)
    write(output,design);print('Frozen separate native completion design')

if __name__=='__main__':main()
