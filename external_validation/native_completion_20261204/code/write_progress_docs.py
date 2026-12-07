"""New-round coverage overlay and concise report; historical tables remain frozen."""
import csv
from datetime import datetime,timezone
import json
from collections import defaultdict
from common import ROOT,write

def main():
    receipt=json.loads((ROOT/'results/scoring_receipt.json').read_text(encoding='utf-8'))
    latest={r['model']:r for r in receipt['model_summaries']}
    complete_notice=('**本轮可执行工作已完成；CellOracle/RegVelo留待审核。** [完成报告](PHASE_REPORT.md)汇总最终结果、实测成本与论文图。\n\n'
                     if set(latest)=={'CellOracle','MAP'} and all(r['complete'] for r in latest.values()) else '')
    previous=ROOT.parent/'genetic_followup_20261203/results/all24_model_coverage.csv'
    with previous.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    for row in rows:
        model=row['model']
        row['assessment_classification']='PRIOR_FROZEN_ROUND'
        row['accepted_for_primary_external_summary']=str(row['completed_external_scoring']).lower()=='true'
        if model in latest:
            item=latest[model];row.update(study='GSE147247 / long-Tcf4-isoform disruption' if model=='CellOracle' else 'GSE306429 / known compounds, held-out culture contexts',
                external_status='COMPLETE_SCORED' if item['complete'] else 'NATIVE_FITS_IN_PROGRESS',scored_native_fits=item['completed_fits'],
                completed_external_scoring=item['complete'],three_seed_advantage_rule_passed=item['numerical_rule_pass'] if item['complete'] else False,
                remaining_gap='' if item['complete'] else 'Await all predeclared fold/seed outputs',source_round='NativeCompletion20261204')
            row['assessment_classification']='FIXED_NATIVE_COMPLETION'
            row['accepted_for_primary_external_summary']=item['complete']
        if model=='CellOracle':
            row.update(external_status='EXPLORATORY_SCORED_SOURCE_QC_REVIEW_REQUIRED',assessment_classification='EXPLORATORY_ALL_ACCESSION_COHORT',accepted_for_primary_external_summary=False,
                remaining_gap='Original-study low-yield exclusions are included; final author QC mapping/primary cohort adequacy awaits review')
        elif model=='MAP' and model not in latest:row.update(external_status='NATIVE_FITS_IN_PROGRESS',remaining_gap='Compatible real inputs prepared; fixed native fits underway',source_round='NativeCompletion20261204')
        elif model=='RegVelo':row.update(external_status='INPUT_REPROCESSING_FOR_USER_REVIEW',remaining_gap='Genuine S/U not verified in processed candidates;5WT SRA containers total99.35GB before raw-read processing',source_round='CandidateCheck20261204')
    complete=lambda r:str(r['completed_external_scoring']).lower()=='true'
    passed=lambda r:str(r['three_seed_advantage_rule_passed']).lower()=='true'
    accepted=lambda r:str(r['accepted_for_primary_external_summary']).lower()=='true'
    summary=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),models_considered=24,models_with_complete_external_scoring=sum(complete(r) for r in rows),
        models_with_any_external_output=sum(int(r['scored_native_fits'])>0 for r in rows),
        models_with_accepted_primary_external_scoring=sum(accepted(r) for r in rows),
        completed_native_fit_scores=sum(int(r['scored_native_fits']) for r in rows),accepted_primary_native_fit_scores=sum(int(r['scored_native_fits']) for r in rows if accepted(r)),
        models_meeting_numeric_rule=[r['model'] for r in rows if passed(r) and accepted(r)],
        models_meeting_numeric_rule_any_assessment=[r['model'] for r in rows if passed(r)],
        exploratory_models=['CellOracle'],remaining_models=[r['model'] for r in rows if not accepted(r)],
        models_without_complete_output=[r['model'] for r in rows if not complete(r)],
        interpretation='Scored coverage is distinct from biological applicability and advantage. Studies, tasks and independent-unit strength differ; no absolute-MSE global ranking.',
        original_546_snapshot_modified=False,previous_105_external_scores_modified=False,atlas_18_scores_modified=False)
    with (ROOT/'results/all24_model_coverage.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write(ROOT/'results/all24_coverage_summary.json',summary)
    details=[]
    for model in ['CellOracle','MAP']:
        item=latest.get(model)
        if model=='CellOracle' and item:
            details.append(f"- **CellOracle（探索性）**：{item['completed_fits']}/{item['planned_fits']}套评分保留；全GEO集合包含原论文排除的低库量样本，正式接纳状态待样本QC审核。")
            continue
        if item and item['completed_fits']:
            gains=item['aggregate_seed_gains'];details.append(f"- **{model}**：{item['completed_fits']}/{item['planned_fits']}套评分；"+('全部预定切分完成。' if item['complete'] else '仍在推进，当前指标不能代替最终结果。')+(f"三个计算种子的整体MSE改善范围为{min(gains):.2f}%–{max(gains):.2f}%。" if item['complete'] else ''))
        else:details.append(f'- **{model}**：真实输入和固定设计已完成，原生运行正在推进。')
    text=f'''# 原生外部验证补充：CellOracle、MAP、RegVelo

{complete_notice}更新UTC：{summary['recorded_utc']}。

{chr(10).join(details)}
- **RegVelo**：当前无已验证的真实S/U处理文件；5个WT样本的SRA容器约99.35GB，原始读段重处理分支留待用户审核。未启动RegVelo训练。

累积**{summary['models_with_complete_external_scoring']}/24模型有完整的外部评测输出，共{summary['completed_native_fit_scores']}套已评分拟合**（包括未完成模型的部分拟合）；其中CellOracle暂列探索性。当前按既有补充标准接纳的是**{summary['models_with_accepted_primary_external_scoring']}/24模型、{summary['accepted_primary_native_fit_scores']}套评分**。这些数字表示覆盖和接纳状态，不代表普遍预测优势；不同任务/研究的MSE不直接排成总榜。

## CellOracle：全GEO探索性案例，样本QC待审核

原论文在“Data processing”节报告对低细胞数样本和一个Tcf4表达异常的WT作了排除，并称后续分析采用3WT/2KO。这轮全GEO方案包含WT1的131细胞、KO1的347细胞和KO2的120细胞等低库量样本，未对应作者最终纳入的cohort。原12套数值和向量全部保留，整体13.68%–14.82%的改善仅描述该全GEO探索性集合；**不据此计为正式接纳的CellOracle独立验证，也不因观察到测试优势而删样本或改跑**。正式样本映射和仅2个作者保留KO能支持何种设计，留待用户审核。见`protocol/CellOracle_QC_review_disposition.json`。

使用GSE147247的5份WT、4份突变皮层库，按数字样本后缀共同分块，轮流留出4个有突变样本的块；下一块作验证，其余训练，WT3只参与训练。数字后缀用于保守地隔离可能共窝/共批次样本，原始资料未提供完整窝别映射，因此不写成已确认的同胞配对。每份样本按身份哈希固定96细胞；原有3种子，4切分共12套。

5份源矩阵已为log-CP10K，逐列expm1总和验证为10000，原样保留；4份源矩阵为整数UMI，使用全源文库和归一化到同一尺度。没有从log表达补造UMI。1000个原生输入与256个输出依据训练WT方差选择，原生输入保留实测Tcf4。官方mm10基序先验在各切分覆盖64–69个所选Tcf4下游输入基因。

原生CellOracle使用既有candidate0、ridge alpha10、10维PCA、k=5邻居插补及3步传播；Tcf4=0的原生干预固定执行。实验基因型主要破坏TCF4长异构体，因此该模拟作为功能受损近似解释。4候选强简单基线仅按独立验证块选择，训练KO不被虚构为个体WT/KO配对。

已完成的结果中，4个突变留出样本有**2个在三个种子下均改善、2个均变差**。整体MSE优势不能表述为所有样本都受益，更不能推广到所有TF干预。逐样本原值见`results/unit_scores.csv`。

## MAP：新细胞系/培养情境

使用GSE306429的真实`layers/counts`：4个人类细胞系A375、A549、HA1E、PC3，每个2块ILD1培养板，共8板。固定belinostat0.1μM、panobinostat0.01μM、24h及DMSO对照；药物选择基于既有确切分子结构和完整板覆盖。每板每条件32个真实单细胞，共768细胞；未将伪bulk孔伪装成单细胞。

轮流留出完整细胞系作测试，另一个作验证，其余2个作训练，4切分×3种子共12套。测试单位累计为8块培养板、4个细胞系情境；文库、抗体标签和孔不增加独立板数。该任务评估已知药物在新细胞系情境的响应，不包装成未见药物预测或人类供体外推。

源13,290基因中10,204个直接匹配已接受的人类MAP词表。各切分从训练RNA方差选出256个准确匹配基因。沿用完整原生预训练SE/MAP-KG编码器，以每个切分/种子新初始化的原生扰动头拟合本任务，保留原有联合损失、优化器、调度器和100epoch/1800秒原生预算逻辑；没有新HPO。训练循环AST与冻结CPU适配器一致。四候选强简单基线均在独立验证细胞系选择为“不变化”。

这项结果描述固定CPU预算下的适配：冷特征编码计入原生预算，缓存复用仍记同样的预算扣除，实际资源表另列真正的编码/缓存访问和更新时间。已完成拟合均因预算结束，不能解释为充分收敛后的MAP能力上限，也不能与旧数据的不同硬件运行直接分离出纯数据集效应。这里的“外部”指原15数据集之外的模型匹配评测；未宣称完整排除了编码器所有预训练语料中的重叠。

初次启动缺少既有CANN共享库环境，在训练前退出；全部12次日志和状态已留证。已补齐启动环境并通过导入检查，数据、模型和种子不变。实际CPU墙钟、训练/验证/推理和主进程RSS分别记录；这不是额外GPU性能试验。

## 复现与审核

- [24模型最新覆盖](results/all24_model_coverage.csv)；[机器可读摘要](results/all24_coverage_summary.json)
- [冻结设计](protocol/design.json)、[原生适配来源](adapters/provenance.json)、[评分原值](results/fit_scores.csv)
- `python external_validation/native_completion_20261204/reproduce.py`：标准库从冻结逐单位均值向量复算现有评分；完整训练另需真实数据与原生资产。
- [五个候选核查及RegVelo待审核材料](../candidate_checks_20261204/README.md)
- [CellOracle样本QC与RegVelo重处理审核清单](REVIEW_QUEUE.md)
- [上一轮6模型18套遗传验证](../genetic_followup_20261203/CURRENT_STATUS.md)

本轮全部文件独立保存。原546套、历史105套以及Atlas18套评分保持冻结；原研究最终公平性审计仍按原记录待完成。
'''
    (ROOT/'CURRENT_STATUS.md').write_text(text,encoding='utf-8')
    (ROOT/'README.md').write_text(f'''# CellOracle / MAP原生外部验证补充

{complete_notice}本轮按用户给出的候选数据继续可执行工作。当前累积{summary['models_with_complete_external_scoring']}/24模型有完整输出，其中CellOracle为探索性；按现有补充标准接纳的是{summary['models_with_accepted_primary_external_scoring']}/24。覆盖、接纳和优势分开报告。

- [方法、结果和当前状态](CURRENT_STATUS.md)
- [24模型最新覆盖表](results/all24_model_coverage.csv)
- [冻结设计](protocol/design.json)、[原生Python适配代码](adapters/)、[逐样本结果](results/unit_scores.csv)
- [标准库离线复算](reproduce.py)
- [论文图与源数据](figures/README.md)
- [候选核查与RegVelo待审核项](../candidate_checks_20261204/README.md)
- [两项审核清单](REVIEW_QUEUE.md)

CellOracle全GEO结果包含原研究排除的低库量样本，暂列探索性，原数值保留，正式样本QC留待审核。MAP采用真实单细胞计数和完整细胞系留出。RegVelo尚缺真实S/U，原始reads重处理留待审核。旧研究冻结文件保持原样。
''',encoding='utf-8')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
