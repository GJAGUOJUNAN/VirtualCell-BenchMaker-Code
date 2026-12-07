"""Publish ten evidence tables from completed analyses; no models or new statistics."""
from pathlib import Path
import csv,hashlib,json,shutil

ROOT=Path(__file__).resolve().parent
AUDIT=ROOT/'methods_revision_20261204'
TABLES=ROOT/'supplementary_tables'

def rows(name):
    with (AUDIT/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def f(value,digits=4):
    if value in ['',None]:return '—'
    return f'{float(value):.{digits}g}'
def board(b):return {'best':'12 h','budget':'30 min'}[b]
def baseline(b):return '原始基线' if b=='original' else '比较基线'
def table(headers,values):
    lines=['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
    for row in values:lines.append('| '+' | '.join(map(str,row))+' |')
    return '\n'.join(lines)

def main():
    TABLES.mkdir(exist_ok=True);sections=[];manifest=[]
    def add(n,title,description,content,sources):
        links=[]
        for i,name in enumerate(sources,1):
            p=AUDIT/name;q=TABLES/f'T{n}_{i}_{p.name}';shutil.copy2(p,q)
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            assert h==hashlib.sha256(q.read_bytes()).hexdigest()
            manifest.append(dict(table=f'T{n}',source=p.relative_to(ROOT).as_posix(),file=q.relative_to(ROOT).as_posix(),sha256=h))
            links.append(f'[数据{i}]({q.relative_to(ROOT).as_posix()})')
        sections.append(f'## 补充表T{n}｜{title}\n\n{description}\n\n{content}\n\n完整数据：'+ '、'.join(links)+'。')

    r=rows('threshold_sensitivity_core.csv')
    content=table(['预算','阈值（%）','参照','优势数／已评估数'],
                  [[board(x['board']),f(x['threshold_pct']),baseline(x['baseline']),x['stable_wins']+'/'+x['scored_groups']] for x in r])
    e=rows('threshold_sensitivity_external.csv');v=[]
    for t in ['0.0','1.0','5.0']:
        a=[x for x in e if x['threshold_pct']==t and x['classification']=='primary_external_assessment']
        passed=[x['model'] for x in a if x['all_seeds_pass']=='True']
        assert len(a)==22 and len(passed)==5
        v.append([f(t),f'{len(passed)}/{len(a)}','、'.join(passed)])
    content+='\n\n'+table(['外部阈值（%）','通过数／主要模型—研究组合数','通过模型'],v)
    add(1,'统一优势阈值敏感性','优势要求三个计算种子的MSE改善率均严格超过所列阈值。主基准比较基线包括11个验证集选择基线和4个默认基线；外部仅统计主要评估，不含探索性或CMonge/Fergusson参照组合。',content,['threshold_sensitivity_core.csv','threshold_sensitivity_external.csv'])

    r=rows('baseline_denominators.csv');v=[]
    for key in ['original','strong']:
        a=[x for x in r if x['baseline']==key];den=[float(x['baseline_macro_mse']) for x in a]
        v.append([baseline(key),len(a),f(min(den),8),f(min(float(x['minimum_unit_baseline_mse']) for x in a),8),*[sum(0<float(x['baseline_macro_mse'])<=t for x in a) for t in [1e-8,1e-6,1e-4,1e-3]]])
    add(2,'相对MSE分母及原始误差尺度诊断','分母为各模型对应共同测试范围上的基线宏平均MSE。同一基线可因测试范围不同重复出现；这些记录不是独立生物学样本。完整表同时列出模型MSE、误差差值、逐单位最小基线MSE及相对MSE。',table(['参照','记录数','最小宏平均MSE','最小逐单位MSE','≤10⁻⁸','≤10⁻⁶','≤10⁻⁴','≤10⁻³'],v),['baseline_denominators.csv'])

    r=rows('missingness_sensitivity.csv');names={'available':'全部已评分组合','paired_model_dataset_set':'两预算共同组合','exclude_D045':'排除D045','missing_outcome_count_bound_no_imputation':'缺失组合计数边界'}
    content=table(['预算','阈值（%）','分析范围','分母','优势数／下界','优势上界'],[[board(x['board']),f(x['threshold_pct']),names.get(x['scope'],x['scope']),x['scored_groups'],x['stable_wins'],f(x['upper_wins'])] for x in r])
    add(3,'D045未完成评估的敏感性','D045的Squidiff及scDFM在12 h下各3项评分为cNA，不补值。计数边界是假设两个缺失组合均不通过或均通过时的优势数范围，不赋予缺失模型预测误差。',content,['missingness_sensitivity.csv'])

    r=rows('round3/validation_available_sensitivity.csv');r=[x for x in r if x['scope']=='validation_available_only']
    add(4,'仅纳入具有独立验证集的11个数据集','排除D008、D027、D048和D059，按与主分析相同的三种子一致优势判据计算。阈值为0%时，12 h由25/66降至11/66，30 min由25/68降至10/68。',table(['预算','阈值（%）','参照','优势数／组合数'],[[board(x['board']),f(x['threshold_pct']),baseline(x['baseline']),x['stable_wins']+'/'+x['model_dataset_groups']] for x in r]),['round3/validation_available_sensitivity.csv','round3/no_validation_default_reference_checks.csv'])

    r=rows('D065_conditional_donor_bootstrap.csv')
    add(5,'D065供体层面的条件Bootstrap区间','固定模型拟合，先平均三个计算种子的单位误差，再对12名供体进行20,000次有放回抽样，计算误差加总后的MSE改善率。随机种子20261204；区间为2.5%和97.5%线性插值分位数。该95%条件百分位区间不包含重训、参数选择或未确认池依赖的不确定性。',table(['模型','预算','供体数','MSE改善率（%）','95%条件区间（%）'],[[x['model'],board(x['board']),x['donors'],f(x['point_gain_pct'],6),f(x['conditional_lower_pct'],6)+' 至 '+f(x['conditional_upper_pct'],6)] for x in r]),['D065_conditional_donor_bootstrap.csv','D065_bootstrap_provenance.json'])

    r=rows('Jerber_pool_donor_bootstrap.csv')
    add(6,'Jerber实验池—供体分层Bootstrap：探索性条件区间','固定拟合并平均计算种子误差，先从3个测试池有放回抽池，再在每个抽中池内有放回抽取其原数量供体，共20,000次；随机种子20261205。区间为95%条件百分位区间，所有模型共用抽样权重。独立测试池数量仅为3，20,000次重抽样不增加独立池数。区间用于描述已拟合预测及这3个观测测试池的条件不确定性，作为探索性估计，未纳入重训和配置选择不确定性。',table(['模型','池数','供体数','MSE改善率（%）','95%条件区间（%）'],[[x['model'],x['pools'],x['donors'],f(x['point_gain_pct'],6),f(x['conditional_lower_pct'],6)+' 至 '+f(x['conditional_upper_pct'],6)] for x in r]),['Jerber_pool_donor_bootstrap.csv','Jerber_bootstrap_provenance.json'])

    r=rows('ranking_common_scope.csv');v=[]
    for d in ['D012','D015','D048','D054']:
        for b in ['best','budget']:
            a=[x for x in r if x['dataset']==d and x['board']==b]
            v.append([d,board(b),len(a),a[0]['all_eight_common_units'],sum(x['rank_unchanged']=='True' for x in a),sum(x['ratio_unchanged']=='True' for x in a)])
    rev=rows('reversal_scope_sensitivity.csv')
    content=table(['数据集','预算','模型数','共同条件数','排名一致数','误差比值一致数'],v)+'\n\n'+table(['阈值（pp）','模型对共同范围反转数','全模型共同范围反转数'],[[f(x['threshold_pp']),x['pair_common_reversals'],x['all_model_common_reversals']] for x in rev])
    add(7,'排名与反转的共同测试范围敏感性','四数据集在8个模型全部种子的共同测试条件上重新汇总；64个排名及相对MSE均一致。反转进一步采用每数据集内全部纳入模型的共同条件，阈值与原判据相同。反转事件共享模型及数据集。',content,['ranking_common_scope.csv','reversal_scope_sensitivity.csv'])

    r=rows('program_coverage_sensitivity_summary.csv');p=rows('program_coverage_paired_cases.csv');by={(x['min_genes'],x['min_fraction']):x for x in p}
    v=[]
    for x in r:
        y=by[x['min_genes'],x['min_fraction']]
        v.append([x['min_genes'],f(100*float(x['min_fraction']))+'%',x['scorable'],x['all_seed_improve'],y['common_scorable_cases'],y['classification_changed']])
    add(8,'Hallmark程序覆盖阈值敏感性','主规则为至少10个唯一映射测量基因且覆盖完整集合至少10%。网格改变可评分程序及案例集合；“共同案例分类改变数”相对于主规则计算。程序优势对覆盖标准存在依赖，不能以变化后的分母直接声称全部结果稳健。',table(['最少基因数','最小覆盖','可评分组合','全种子优势数','与主规则共同案例数','共同案例分类改变数'],v),['program_coverage_sensitivity_summary.csv','program_coverage_paired_cases.csv'])

    r=rows('round2/information_matched_core_summary.csv');label={'control_information_matched':'对照信息匹配：无变化','task_available_information':'任务可用信息：所选基线'}
    content=table(['模型','数据集','预算','比较层次','平均改善率（%）','种子极差（%）','3种子均改善'],[[x['model'],x['dataset'],board(x['board']),label[x['comparison_level']],f(x['mean_gain_pct'],6),f(x['minimum_gain_pct'],6)+' 至 '+f(x['maximum_gain_pct'],6),'是' if x['all_seed_improve']=='True' else '否'] for x in r])
    e=rows('round2/information_matched_external_seed.csv')
    content+='\n\n'+table(['外部探索性模型','种子','比较层次','改善率（%）'],[[x['model'],x['seed'],label[x['comparison_level']],f(x['gain_pct'],6)] for x in e])
    add(9,'CellOracle与RegVelo的分层信息比较','各比较复用相同模型误差，仅改变参照。对照信息匹配基线仅使用查询对照表达；任务可用信息基线可利用训练干预表达。模型仍有调控先验、RegVelo剪接信息及验证响应，因此不称为全部输入信息完全匹配。极差是计算种子范围，不是置信区间；外部CellOracle仍为来源QC未确认的探索性评估。',content,['round2/information_matched_core_summary.csv','round2/information_matched_core_seed.csv','round2/information_matched_external_seed.csv'])

    r=rows('round3/all15_verified_baseline_choices.csv');checks=json.loads((AUDIT/'round3/server_recheck/dataset_results.json').read_text());by={x['dataset']:x for x in checks}
    v=[]
    for x in r:
        y=by[x['dataset']]
        v.append([x['dataset'],'验证选择' if x['validation_available']=='True' else '默认',*[f(x[f'candidate{i}_validation_mse'],7) for i in range(3)],'c'+x['selected_candidate'],y['units'],'一致' if y['all_selected_arrays_exact'] and y['all_original_arrays_exact'] else '不同'])
    add(10,'简单基线选择及独立复算一致性','使用原训练、验证与查询面板复算，全部数据集选择完成并保存后再载入测试表达。11项验证选择、4项默认候选0；60份面板哈希、726个单位的最终选定及原始参照预测一致，546次评分的基线误差对应一致。无验证数据集的候选验证误差为不可用，不填写为0。D008未选趋势候选的最大元素差为1.49×10⁻⁸、MSE差为2.51×10⁻¹¹，选定预测完全一致；本次复现不替代完整历史系统访问记录。',table(['数据集','选择类型','c0验证MSE','c1验证MSE','c2验证MSE','所选','测试单位数','所选及原始预测'],v),['round3/all15_verified_baseline_choices.csv','round3/server_recheck/dataset_results.json','round3/server_recheck/all_candidate_test_comparisons.csv','round3/all546_baseline_snapshot_reconciliation.csv'])

    (ROOT/'SUPPLEMENTARY_TABLES_ZH.md').write_text('# 补充证据表\n\n各表呈现模型比较的敏感性、条件不确定性及基线选择一致性。数值仅作显示舍入，完整精度见CSV。\n\n'+'\n\n'.join(sections)+'\n',encoding='utf-8')
    (TABLES/'manifest.json').write_text(json.dumps(dict(tables=10,new_model_fits=0,new_statistical_analyses=False,files=manifest),indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(dict(tables=10,source_files=len(manifest),model_fits=0)))

if __name__=='__main__':main()
