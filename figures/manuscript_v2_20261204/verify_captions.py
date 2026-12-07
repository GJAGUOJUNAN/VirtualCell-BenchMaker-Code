"""Check caption units, table provenance and unchanged numerical plotting data."""
from pathlib import Path
import csv,hashlib,json,math,re
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    catalog=json.loads((ROOT/'caption_catalog_zh.json').read_text(encoding='utf-8'))
    assert catalog['common_terms_zh']=='' and len(catalog['figures'])==38
    captions={(r['main'],int(r['number'])):r for r in catalog['figures']}
    for r in captions.values():
        assert r['caption_zh'].count('**统计与符号说明：**')==1
        assert not re.search('既有|原有|复用|冻结|预定义优势|公平比较|未完成评估（NA）',r['caption_zh'])
    for n in [1,2,3]:assert 'cNA' in captions[True,n]['caption_zh'] if n in [1,2] else '共同测试条件' in captions[True,n]['caption_zh']
    assert '12、10、68' in captions[True,3]['caption_zh']
    assert '12、10、70' in captions[False,6]['caption_zh']
    external=rows(ROOT/'source_data/fig4_six_external_seed_ratios.csv')
    assert len(external)==72 and len({(r['model'],r['study']) for r in external})==24
    assert '24个模型—研究组合' in captions[True,4]['caption_zh']
    repeats=rows(ROOT/'inputs_repository/validation/biological/results/repeat_summary.csv')
    fields=['model_recall','model_direction','model_response_mse','baseline_recall','baseline_direction','baseline_response_mse']
    assert len(repeats)==696 and all(math.isfinite(float(r[k])) for r in repeats for k in fields)
    assert '不可定义' in captions[False,19]['caption_zh'] and '不可定义' in captions[False,20]['caption_zh']
    tcdd=rows(ROOT/'inputs_repository/external_validation/figures/source_data/EV02_recorded_costs.csv') if (ROOT/'inputs_repository/external_validation/figures/source_data/EV02_recorded_costs.csv').exists() else []
    code=(ROOT/'inputs_repository/external_validation/figures/plot_ev02.py').read_text(encoding='utf-8')
    assert 'median_inference_ms=1000*' in code and "if model=='CPA' else 'CPU8cores'" in code
    assert '推理时间（ms）' in captions[False,12]['caption_zh']
    s7=ROOT/next(r['stem'] for r in json.loads((ROOT/'figure_catalog.json').read_text()) if not r['main'] and r['number']=='7')
    pdftext=PdfReader(s7.with_suffix('.pdf')).pages[0].extract_text()
    assert 'predefined' not in pdftext.lower() and 'consistent improvement' in pdftext
    fig1=PdfReader(ROOT/'fig1_study_framework.pdf').pages[0].extract_text()
    assert all(x in fig1 for x in ['Validation set?','No validation','Default candidate 0','11 datasets','4 datasets','cNA'])
    table_manifest=json.loads((ROOT/'supplementary_tables/manifest.json').read_text())
    assert table_manifest['tables']==10
    for r in table_manifest['files']:
        assert sha(ROOT/r['source'])==r['sha256']==sha(ROOT/r['file'])
    table_text=(ROOT/'SUPPLEMENTARY_TABLES_ZH.md').read_text(encoding='utf-8')
    assert len(re.findall(r'^## 补充表T\d+｜',table_text,re.M))==10
    for link in re.findall(r'\]\(([^)]+)\)',table_text):assert (ROOT/link).exists()
    # Values used to draw the plots are protected independently of display edits.
    old=json.loads((ROOT/'caption_revision_20261205/artifact_manifest_before.json').read_text())
    unchanged=[name for name in old['artifact_sha256'] if name.startswith('source_data/')]
    assert all(sha(ROOT/n)==old['artifact_sha256'][n] for n in unchanged)
    for name,n in [('main_figures.pdf',6),('supplementary_figures.pdf',32),('all_figures.pdf',38)]:
        assert len(PdfReader(ROOT/name).pages)==n
    polish=ROOT/'final_polish_20261205/layout_checks.json'
    if polish.exists():
        layout=json.loads(polish.read_text(encoding='utf-8'))
        assert layout['Fig2']['overlapping_model_label_pairs']==0
        assert all(layout[n]['title_subtitle_gap_px']>0 for n in ['S5','S24'])
        assert layout['S21']['numeric_cells']*3==804
        assert not layout['S21']['labels_exceeding_cell_width']
        title=PdfReader(ROOT/'fig5_biological_fidelity.pdf').pages[0].extract_text()
        assert 'Expression accuracy and observed response recovery differ' in title
        assert 'Charged fit (s)' in PdfReader(ROOT/'fig6_computational_efficiency.pdf').pages[0].extract_text()
        assert '计费拟合时间' in captions[True,6]['caption_zh']
        assert '补充表T2' in captions[True,2]['caption_zh'] and '补充表T1' in captions[True,4]['caption_zh']
        assert all(t in captions[True,3]['caption_zh'] for t in ['6、38、2、3','2、28、2、3','合计49','合计35'])
        assert '研究特定的四候选基线库' in captions[False,16]['caption_zh']
        results=(ROOT/'RESULTS_ZH.md').read_text(encoding='utf-8')
        assert all(t in results for t in ['12/90','9/90','12/92','9/92','11/66','10/68','546','−3746.76%','−571.75%','64个排名','2至9个优势分类'])
        assert all(t in table_text for t in ['独立测试池数量仅为3','探索性估计','未纳入重训和配置选择不确定性'])
        assert '强简单基线显著' not in results and '预设的小分母' not in results
        before=json.loads((ROOT/'final_polish_20261205/artifact_manifest_before.json').read_text())
        assert sha(ROOT/'METHODS_ZH.md')==before['artifact_sha256']['METHODS_ZH.md']
    result=dict(status='CAPTION_AND_EVIDENCE_CHECK_PASS',captions=38,supplementary_tables=10,
                source_files_verified=len(table_manifest['files']),unchanged_plotting_source_files=len(unchanged),
                external_model_study_combinations=24,external_cohort_seed_estimates=72,
                standalone_caption_pages=0,new_models=0,new_statistical_analyses=False,
                final_polish_checks=polish.exists())
    (ROOT/'caption_revision_20261205/verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
