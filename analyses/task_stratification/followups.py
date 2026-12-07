"""Task stability, endpoint agreement and candidate-model scope from existing evidence."""
from pathlib import Path
import ast,csv,json,collections,itertools,math,os
R=Path(os.environ["VCB_REPO_ROOT"]);O=Path(__file__).parent/'results'
from reanalyze import task,write,readcsv,META,INFO
def truth(v):return str(v).lower()=='true'
g=readcsv(O/'01_model_dataset_budget_gains.csv')
for x in g:x['gain']=ast.literal_eval(x['seed_gain_optimized_pp']);x['pass']=min(x['gain'])>0
stability=[]
for m,b,t in sorted({(x['model'],x['board'],x['subtask']) for x in g}):
 rows=[x for x in g if (x['model'],x['board'],x['subtask'])==(m,b,t)];passing=[x['dataset'] for x in rows if x['pass']]
 stability.append(dict(model=m,board=b,subtask=t,eligible_datasets=len(rows),advantaged_datasets=len(passing),all_eligible_datasets_advantaged=len(passing)==len(rows),cross_dataset_assessable=len(rows)>1,passing_datasets=passing,nonpassing_datasets=[x['dataset'] for x in rows if not x['pass']]))
write('11_model_within_task_stability.csv',stability)
primary=[x for x in readcsv(R/'validation/biological/results/endpoint_decisions.csv') if float(x['fraction'])==.05]
assert len(primary)==116
endpoint=[]
for x in primary:
 x=dict(x);x['subtask']=task(x['dataset'],x['model']);x['MSE_advantage']=truth(x['overall_mse_better_all_seeds']);x['joint_advantage']=all(x[k]=='PASS' for k in ['recall_decision','direction_decision','response_mse_decision']);x['overlap']=x['MSE_advantage'] and x['joint_advantage'];endpoint.append(x)
assert (sum(x['MSE_advantage'] for x in endpoint),sum(x['joint_advantage'] for x in endpoint),sum(x['overlap'] for x in endpoint))==(24,16,6)
write('12_response_endpoint_task_records.csv',endpoint)
agreement=[]
for t in sorted({x['subtask'] for x in endpoint}):
 rows=[x for x in endpoint if x['subtask']==t];agreement.append(dict(scope='original_full_scope',subtask=t,comparisons=len(rows),MSE_advantages=sum(x['MSE_advantage'] for x in rows),joint_advantages=sum(x['joint_advantage'] for x in rows),overlap=sum(x['overlap'] for x in rows)))
cal=readcsv(R/'review_strengthening/metric_calibration_20261206/summary/all_model_decisions.csv')
print('Calibration schemes',sorted({x['scheme'] for x in cal}),'cutoffs',sorted({x['cutoff'] for x in cal}))
for scheme in sorted({x['scheme'] for x in cal}):
 rows=[x for x in cal if x['scheme']==scheme and float(x['cutoff'])==10]
 for t in sorted({task(x['dataset'],x['model']) for x in rows}):
  part=[x for x in rows if task(x['dataset'],x['model'])==t]
  agreement.append(dict(scope=scheme+'_cutoff10',subtask=t,comparisons=len(part),MSE_advantages=sum(truth(x['MSE_advantage']) for x in part),WMSE_advantages=sum(truth(x['WMSE_advantage']) for x in part),joint_advantages=sum(truth(x['joint_advantage']) for x in part),overlap=sum(truth(x['MSE_advantage']) and truth(x['joint_advantage']) for x in part),WMSE_joint_overlap=sum(truth(x['WMSE_advantage']) and truth(x['joint_advantage']) for x in part)))
write('13_endpoint_agreement_by_task.csv',agreement)
# Reassess relevance, not unperformed runtime compatibility. No missing repository is treated as unavailable code.
MAP={
'scPRAM':('C1','G1/G4仅作通用条件适配候选，非本轮已核实接口','已见处理跨背景响应；与C1目标一致'),
'scDisInFact':('C1','C2需核实多条件组合编码是否对应药物组合；G类接口未验收','批次/条件解耦包含预测功能，不能因也做整合而排除'),
'scPreGAN':('C1','','已有处理到留出细胞背景的响应预测'),
'SCREEN':('C1','','已有处理向留出细胞背景迁移'),
'SAMS-VAE':('G1;G2','组合编码及当前标签映射需验收','稀疏加性干预RNA生成与遗传任务相关'),
'AttentionPert':('G1;G2','GO/Gene2Vec覆盖和当前基因面板接口需验收','原生单/多基因预测，不能仅因未冻结参评而判不相关'),
'scCausalVI':('C1','G1/G4为条件适配候选；因果识别与群体预测分开','反事实RNA预测与响应迁移相关'),
'Dynamo':('G3','T1/T2的实际时间校准与输出变换待核','需剪接/代谢标记动力学；不能在已为RegVelo提供剪接层的面板上直接声称无输入'),
'scouter':('G1','G2的组合支持需核实；基因嵌入覆盖需验收','未知遗传干预RNA预测与G1具有功能关联'),
'cycleCDR':('C1','撤药预测不是当前八类中的独立终点','处理/撤药状态预测不意味着在现有条件下不可用'),
'scCADE':('G1;C1','具体处理编码、协变量和原生接口待核','条件反事实表达与遗传/化学响应任务相关'),
'scVAEder':('C1','潜空间中间状态生成不自动等于有实际时间的T1/T2','处理条件表达生成与迁移功能相关'),
'coupleVAE':('C1','','未测处理条件RNA分布预测'),
'scREMOTE':('G3','配对RNA–ATAC、motif与染色质接触先验是否可获得未验收','额外输入有实质要求，但未核实前不写成全局科学排除'),
'BioDSNN':('G1;G2','图先验/基因ID覆盖与当前接口待验收','原生多基因响应预测'),
'scOTM':('C1','','未配对RNA与条件响应映射'),
'ARTEMIS':('T1;T2','目标时间尺度和快照要求待验收','原生未测时间点表达预测'),
'W1NN':('C1','','高维对照/处理分布映射与迁移任务相关'),
'scLDM':('C1','','条件扩散RNA响应预测'),
'DGP-LA':('C1','C2组合编码和药物结构/靶点/PPI输入待核','新药/细胞背景预测与C1响应任务相关'),
'PertAdapt':('G1','G2支持及预训练权重覆盖待核','将基础表示用于遗传干预预测，不能按纯编码器排除'),
'MultiPert':('G1','ADT是否为当前变体必要输入待核；G2组合支持待核','RNA/蛋白联合目标不自动排除其RNA预测功能'),
'scBalFlow':('C1','C2的组合编码与SMILES/剂量输入待核','药物响应条件流生成'),
'CFM-GP':('C1','未证实遗传KO或未见处理的原生接口','已有刺激/感染/药物条件RNA生成，不能由名称扩大能力'),
'scREPA':('C1','外部scFM教师嵌入与当前条件接口待验收','对照/处理RNA与表示对齐的跨背景转移'),
'GRN-dynamics':('G3;T1;T2','时序、先验及RNA输出映射待核；伪时间不直接替代真实时间','可执行调控与群体动力学功能相关'),
'LatentCausalDiffusion':('G2','G1适配及干预标签覆盖待验收','已有基因的未见组合RNA预测'),
'CardamomOT':('G3;T1;T2','burst/隐蛋白假设、时间尺度及输出基因映射待核','机制时间生成与基因干预模拟'),
'INVAE (Yeh–Liou 2023)':('C1','target_data是否含目标处理表达需读实际入口，不能仅凭摘要认证无泄漏','目标背景对照到处理RNA预测相关'),
'CauTrigger':('G3','TF/CRE上游输入及原生下游分子集合与256基因的对应待核','具有干预分子输出；不是只有终末状态分类'),
'CSTATE':('G1;C1','G2组合支持与前端编码权重待核','处理后RNA集合预测，不能按纯表征模型排除'),
'scDRP':('G1;C1','现有组合主实验仅效应幅度，不直接计入完整有符号RNA的G2/C2','主RNA/ITE输出相关；组合能力需独立界定'),
'Departures':('G1;C1','G2组合支持及连续/离散输出的RNA映射待核','原生遗传/药物后细胞状态分布预测'),
'PI-SDE':('T1;T2','真实时间与可选生长先验的输入匹配待核','原生真实时间快照及未见时间RNA预测'),
'scMix':('T1;T2','历史快照数量、真实时间及Δt要求待核','原生缺失/未来RNA快照预测'),
'GRAPE':('G1','G2及基因描述/序列/biotype/先验图覆盖待核','原生异构基因图遗传响应预测'),
'graphVCI':('G1;C1','处理/协变量及GRN先验接口待核','图因果条件RNA及边际效应预测相关'),
'Manatee':('G3','TF集合、TRRUST方向/目标定义与RNA输出映射待核','可干预TF潜变量生成目标RNA')}
assert set(MAP)=={x['method'] for x in META['retired']}
core={x['method']:x for x in META['historical_core']};audit=[]
for x in META['retired']:
 n=x['method'];old=core[n];tasks,conditions,reason=MAP[n]
 audit.append(dict(model_id=x['model_id'],model=n,task_relevance=tasks,extra_conditions=conditions or '实际接口、输入和信息边界仍需执行前核对',reassessment=reason,scientific_exclusion_established=False,decision='任务相关的未参评候选；维持24选定模型定位',historical_execution_reason=x['calculation_status'],native_input_record=old['native_input'],native_output_record=old['native_output'],paper_doi=old['formal_doi'],primary_source=old['publisher_url'],source_evidence_location=old['objective_evidence_location'],verification_scope='历史原文定向记录＋本轮八任务对照；非本轮完成原生运行验收'))
write('14_unselected_38_reassessment.csv',audit)
# Full original records retained to distinguish historic selection from new task relevance.
write('15_candidate_scope_original_records.csv',[dict(model=x['method'],**{k:v for k,v in x.items() if k in ['model_id','primary_objective','native_input','native_output','objective_evidence_location','formal_doi','publisher_url','evidence_status']}) for x in META['historical_core'] if x['method'] in MAP])
within=[x for x in stability if x['cross_dataset_assessable']]
allwins=[x for x in within if x['all_eligible_datasets_advantaged']]
rev=readcsv(O/'03_cross_dataset_reversals_annotated.csv');rev=[x for x in rev if float(x['threshold_pp'])==1]
bytask=collections.Counter(x['task_a_dataset_a'] for x in rev if x['task_category']=='same_single_subtask')
info_equal=[x for x in rev if x['task_category']=='same_single_subtask' and not truth(x['documented_access_categories_differ'])]
summary=json.loads((O/'summary.json').read_text('utf-8'));summary.update(unselected_reassessed=38,unselected_with_current_scientific_exclusion=0,same_task_reversal_by_task=dict(bytask),same_task_reversals_with_equal_documented_access_categories=len(info_equal),all_available_datasets_advantaged_within_task=allwins,model_task_budget_cross_dataset_assessable=len(within))
(O/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),'utf-8')
print('Same-task reversal counts',dict(bytask),'same documented information category',len(info_equal))
print('All-dataset advantages within a task:',allwins)
print('Endpoint task counts:',[x for x in agreement if x['scope']=='original_full_scope'])
print('Unselected models:38 reassessed; no blanket scientific exclusion supported.')
