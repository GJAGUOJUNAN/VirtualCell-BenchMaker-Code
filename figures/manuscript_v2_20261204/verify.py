"""Read-only standard-library source/artifact and frozen-display-anchor checks."""
from pathlib import Path
import csv,hashlib,json,math,struct

ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvrows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    frozen=json.loads((ROOT/'frozen_input_manifest.json').read_text(encoding='utf-8'))
    for r in frozen['inputs']:assert sha(ROOT/'inputs_repository'/r['path'])==r['sha256'],r['path']
    manifest=json.loads((ROOT/'artifact_manifest.json').read_text(encoding='utf-8'))
    assert (manifest['main_figures'],manifest['supplementary_figures'],manifest['cnsplots'])==(6,32,'0.8.0')
    for name,expected in manifest['artifact_sha256'].items():assert sha(ROOT/name)==expected,name
    cat=json.loads((ROOT/'figure_catalog.json').read_text(encoding='utf-8'));assert len(cat)==38
    for e in cat:
        stem=ROOT/e['stem'];assert '<image' not in stem.with_suffix('.svg').read_text(encoding='utf-8')
        w,h=struct.unpack('>II',stem.with_suffix('.png').read_bytes()[16:24]);ew,eh=[v/25.4*600 for v in e['size_mm']]
        assert abs(w-ew)<2 and abs(h-eh)<2,(e['stem'],w,h,ew,eh)
    assert not list(ROOT.glob('*_with_legends.pdf'))
    assert not (ROOT/'review_pages').exists()
    profile=json.loads((ROOT/'main_visual_profile.json').read_text())
    assert sorted(profile)==['1','2','3','4','5','6']
    assert all(e['minimum_font_pt']>=9 for e in profile.values())
    bars=csvrows(ROOT/'source_data/fig2_six_complete_bar_positions.csv')
    assert len(bars)==182
    assert all(-18<=float(r[k])<=4 for r in bars for k in ['original_display','strong_display'])
    sets=csvrows(ROOT/'source_data/fig5_six_all16_intersections.csv')
    assert len(sets)==16 and sum(int(r['count']) for r in sets)==116
    assert sum(int(r['count']) for r in sets if r['MSE']=='True')==24
    assert sum(int(r['count']) for r in sets if all(r[k]=='True' for k in ['Recall','Direction','Amplitude']))==16
    assert sum(int(r['count']) for r in sets if all(r[k]=='True' for k in ['MSE','Recall','Direction','Amplitude']))==6
    cost=csvrows(ROOT/'source_data/fig6_six_native_cost_examples.csv')
    assert len(cost)==24 and len({r['model'] for r in cost})==24
    approved=json.loads((ROOT/'approved_main_manifest.json').read_text())
    for name,expected in approved['files'].items():assert sha(ROOT/name)==expected,name
    supplemental=json.loads((ROOT/'supplement_visual_profile.json').read_text())
    assert {int(k) for k in supplemental}==set(range(1,33))
    assert all(e['minimum_font_pt']>=9 for e in supplemental.values())
    seed_count=0
    for n in range(20,24):
        for r in csvrows(ROOT/'source_data'/f'subfig{n}_all_seed_values.csv'):
            for key,value in r.items():
                if key and key.startswith(('best /','budget /')) and value:
                    assert math.isfinite(float(value)) and float(value)>0;seed_count+=1
    assert seed_count==546,seed_count
    resources=csvrows(ROOT/'source_data/all546_resource_and_performance_records.csv')
    assert len(resources)==546 and len({(r['board'],r['dataset'],r['model'],r['seed']) for r in resources})==546
    assert all(int(r['cpu_cores'])==8 for r in resources)
    decisions=csvrows(ROOT/'source_data/fig9_all116_frozen_decisions.csv')
    mse=lambda r:r['overall_mse_better_all_seeds'].lower()=='true'
    joint=lambda r:r['gene_joint_decision']=='PASS'
    assert (len(decisions),sum(mse(r) for r in decisions),sum(joint(r) for r in decisions),sum(mse(r) and joint(r) for r in decisions))==(116,24,16,6)
    assert len(csvrows(ROOT/'source_data/fig9_all348_repeat_metrics.csv'))==348
    coverage=csvrows(ROOT/'source_data/fig8_status.csv')
    assert len(coverage)==24 and sum(r['accepted_for_primary_external_summary'].lower()=='true' for r in coverage)==22
    assert sum(int(r['scored_native_fits']) for r in coverage)==147
    assert sum(int(r['scored_native_fits']) for r in coverage if r['accepted_for_primary_external_summary'].lower()=='true')==135
    memory=csvrows(ROOT/'source_data/figure_S3_recorded_resources.csv')
    assert len(memory)==546 and sum(bool(r['npu_gib']) for r in memory)==414
    print(json.dumps(dict(status='FIGURE_SOURCE_AND_ARTIFACT_CHECK_PASS',main_figures=6,supplementary_figures=32,frozen_plotting_inputs=len(frozen['inputs']),preserved_core_seed_scores=546,biological_comparisons=116,primary_external_fits=135,exploratory_external_fits=12,new_model_fits=0)))

if __name__=='__main__':main()
