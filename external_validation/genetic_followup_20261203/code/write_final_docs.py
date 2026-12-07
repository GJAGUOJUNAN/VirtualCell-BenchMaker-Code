"""Summarize existing scored outputs; no fitting, HPO or new statistical analysis."""
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]

def main():
    receipt=json.loads((ROOT/'results/scoring_receipt.json').read_text(encoding='utf-8'));assert receipt['fits']==18
    coverage=json.loads((ROOT/'results/all24_coverage_summary.json').read_text(encoding='utf-8'))
    costs=list(csv.DictReader((ROOT/'results/resource_costs.csv').open(encoding='utf-8')))
    rows=[]
    for item in receipt['models_summary']:
        model=item['model'];parts=[r for r in costs if r['model']==model]
        median=lambda field:statistics.median(float(r[field]) for r in parts)
        rows.append(f"| {model} | 3/3 | {item['seed_min_gain_percent']:.2f}% 至 {item['seed_max_gain_percent']:.2f}% | {median('launch_to_exit_wall_seconds'):.1f} | {median('inference_seconds'):.2f} | {median('peak_rss_kib')/1024**2:.2f} |")
    table='\n'.join(rows)
    status=f'''# 遗传扰动外部验证：已完成18套评分

本轮6个模型 × 3个计算种子全部完成原生拟合、预测和评分。数据来自新的Whole-brain CRISPR Atlas，固定16只小鼠，按6只训练、2只验证、8只测试隔离，8个真实扰动条件和统一256基因终点。

在这个有限测试面板上，6个模型均未达到“3个种子各自较强基线改善超过1%”的预设数值标准。全部结果保留，包括Squidiff明显的种子不稳定性。通过验证集选出的强基线是训练条件均值，测试宏平均MSE为0.026504930998556074。

| 模型 | 完成种子 | MSE改善范围（正值为更好） | 总墙钟中位数/s | 推理中位数/s | 主进程RSS峰值中位数/GiB |
|---|---:|---:|---:|---:|---:|
{table}

本轮完成后，累积21个模型具有外部评测输出，共123套评分；此前冻结轮次的5个数值标准通过项保持原记录。MAP、CellOracle、RegVelo另行按用户新给出的候选数据继续核查/推进，见`../native_completion_20261204/`和`../candidate_checks_20261204/`。此处的21/24是本轮结项时点，不随新任务自动改写。

## 对两条主线的作用

模型比较方面，新增结果表明，在固定配置和本次动物留出条件下，复杂模型并未普遍优于强简单基线。跨数据集比较方面，这为判断原数据集上的优势能否保持提供了新的外部研究证据。不同研究的原始MSE不能直接排成一个总榜，应比较各自相对强基线的优势及其稳定性。

## 设计与原生输入

固定数据版本为`a7c65dc0a64da4bd47cf6ef5f4dec6c7ef745e87`，选取WB8588_2单个Flexpool。每只动物每个条件32个细胞，共4608个实测RNA细胞；测试2048个处理细胞，另256个独立测试动物对照用于查询。8个靶点是Maf、Cdkn2a、Gucy2e、Lhx3、Myod1、Adora2a、Htr6和Notch4。细胞身份和UMI总量已与原始H5AD逐一对应。Notch4转录本不在源RNA特征中，其真实扰动标签保留；没有补造RNA表达。

沿用已有候选配置和种子11017、22039、33071，未新增HPO。基线组合为不变化、训练条件均值、查询锚定平均响应及alpha=10的岭回归响应；按验证动物/条件等权MSE选择。原生模型使用其所需的真实输入和固定输出投影；State采用原生gene-input ST从头训练，scDFM采用原生Origin构造，均不包装成预训练权重直接迁移。

GEARS和PerturbNet使用CPU；GPerturb、Squidiff、State、scDFM使用Ascend 910B4 NPU。每个拟合8个CPU逻辑核。训练计时沿用各模型原生口径：部分是训练/验证墙钟，Squidiff和scDFM是累计训练更新时间。因此效率图使用实际启动至退出墙钟及分别记录的训练、验证、推理成本。本轮不能用于严格相同训练加验证墙钟预算的因果比较。RSS只覆盖主进程；NPU内存是实际分配张量峰值，功率、能耗和价格没有记录。

## 证据范围与未纳入项

生物学测试样本量为8只动物，来自一个实验池；3个计算种子不增加动物数。该任务评估已知干预在未见动物上的总体RNA响应，不等同于未见基因预测或独立实验池复现。

CellOracle在预定Maf/Lhx3/Myod1三TF任务上，原生模拟因Lhx3有效调控连接不足而拒绝执行；保留缺失，不改成单TF任务，也不按预测失败计分。GSE274058的5只动物中，mSafe单靶内部对照计数为0、3、5、0、12，未达到事先要求的每动物每条件32细胞，故未进入正式训练。RegVelo所需真实spliced/unspliced层不在Flex数据中，单独保留输入缺口。

## 图表、复现与文件

已输出EVG01“独立动物遗传响应预测”和EVG02“实测性能与计算成本”，各有PDF、SVG、600dpi PNG、Python代码及源表，见`figures/README.md`。已实际渲染检查；SVG面板为可编辑矢量。

`python external_validation/genetic_followup_20261203/reproduce.py`使用Python标准库从冻结动物/靶点/基因均值重新计算18套MSE与优势，核对通过。完整训练回放还需要原始RNA、原生环境和模型资产。

原546套结果、先前105套外部评分及旧结项记录保持冻结；本轮完成状态不代替原研究待完成的最终公平性审计。

来源：[官方数据](https://huggingface.co/datasets/perturbai/wholebrain_crispr_atlas)、[官方代码](https://github.com/jinlabneurogenomics/wholebrainperturbseq)、[GSE274058](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE274058)。
'''
    (ROOT/'CURRENT_STATUS.md').write_text(status,encoding='utf-8')
    (ROOT/'README.md').write_text('''# 遗传扰动外部验证补充

**已完成：6模型、18套原生拟合/预测/评分，8只独立测试动物，1个Flexpool。** 在固定面板及配置下，6模型均未达到预设的三种子优势标准。

- [可汇报的方法与结果](CURRENT_STATUS.md)
- [图表、图注与绘图代码](figures/README.md)
- [逐模型汇总](results/model_summary.csv)、[逐生物学单位评分](results/unit_scores.csv)、[实际资源成本](results/resource_costs.csv)
- [累积24模型覆盖表](results/all24_model_coverage.csv)：本轮结项时21模型/123套有评测输出，覆盖不等于优于基线。
- [离线复算入口](reproduce.py)：标准库重新计算均值向量上的18套MSE与优势；训练需要原数据、环境及资产。
- [本轮结项记录](closeout.json)

原546套、先前105套外部评分和旧结项记录保持冻结。用户随后授权的CellOracle/MAP/RegVelo候选补充在[新工作目录](../native_completion_20261204/)单独记录。
''',encoding='utf-8')
    closeout=dict(scope='Atlas2026 six-model genetic follow-up only',status='COMPLETE_SCORED',recorded_utc=datetime.now(timezone.utc).isoformat(),
        models=6,native_fits=18,numerical_advantage_passes=0,independent_test_animals=8,independent_pools=1,
        cumulative_at_this_closeout=coverage,new_candidate_work_separate=True,
        original_546_snapshot_modified=False,previous_105_external_scores_modified=False,original_final_fairness_audit='PENDING',
        native_training_replay_packaged=False,offline_scoring_reproduction='PASS_18_FROM_FROZEN_MEAN_VECTORS',
        figures=['EVG01_independent_genetic_validation','EVG02_measured_computational_efficiency'])
    (ROOT/'closeout.json').write_text(json.dumps(closeout,indent=2),encoding='utf-8')
    (ROOT/'figures/README.md').write_text('''# External genetic validation figures

Both figures use cnsplots0.8.0 with the manuscript model colours, bold Arial typography and vector scientific panels. Each has Python source, PDF, SVG,600dpi PNG, source CSV tables and input-hash provenance. The renderer requires numpy, pandas, matplotlib and cnsplots. Run `plot_EVG01.py` and `plot_EVG02.py` from this directory or the repository root.

## EVG01 — Genetic response prediction in eight held-out mice

**A**, frozen animal-disjoint design:6 training,2 validation and8 test mice from one Flexpool,32 cells per animal/condition,8 targets and256 training-selected output genes. Test-cell count includes non-targeting query controls. **B**, each model's cohort MSE divided by the validation-selected strong baseline MSE; symbols identify three computational seeds and lines show their range, not a confidence interval. Values below1 favour the model. **C**, seed-median MSE ratios for individual test mice after averaging targets. **D**, seed-median ratios for targets after averaging test mice. Heatmap colours use log2 ratios, clipped to0.25–4 for visual contrast; numeric annotations report actual ratios beyond these limits. A black dot identifies a unit whose improvement exceeds1% in all three seeds. Notch4* denotes a genuine intervention label whose transcript is absent from measured source features. The primary aggregate cohort endpoint is inB, so heatmap medians must not be substituted for its ratio of macro MSEs. Biological test n=8 animals; no seed or cell is counted as another animal.

Core result: none of the6 models passes the frozen three-seed aggregate advantage rule in this panel. Squidiff shows marked seed instability; all outcomes are retained.

## EVG02 — Measured prediction quality and computational cost

**A**, median observed launch-to-exit wall time against median cohort error ratio. Small points show individual seeds; horizontal/vertical lines show seed ranges. Model colour is shared withEVG01, open symbols indicate CPU and filled symbols CPU+NPU. The star is the actual measured four-candidate baseline portfolio, including validation selection. A ring identifies an observed nondominated point among these finite runs; the plot makes no extrapolated efficiency claim. **B**, native training, validation and inference component times: medians with seed ranges. **C**, median measured main-process RSS and NPU allocated-tensor peaks. Dashes denote device memory inapplicable to CPU runs. Parent RSS excludes child/helper processes; allocated tensor peaks are not total physical HBM usage. Native budget clocks and representations differ, as recorded before fitting in`protocol/budget_accounting.json`; total elapsed costs are reported as observed. No power, energy or price was measured.

Core result: the measured baseline portfolio has lower error and lower elapsed cost than all six model medians in this task. This is a panel-specific observation under the recorded native implementations.

The final PNGs were rendered and visually inspected at native/export and reduced scale. SVGs contain no embedded raster image elements. Matplotlib's editable SVG fallback is used when cnsplots cannot find MuPDF `mutool`; this does not rasterize the panels.
''',encoding='utf-8')
    print('Wrote scoped final report, figure captions and closeout from18 frozen scores')

if __name__=='__main__':main()
