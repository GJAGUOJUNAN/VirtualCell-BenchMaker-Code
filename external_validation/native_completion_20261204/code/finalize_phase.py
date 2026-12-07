"""Close only the executable native-completion phase; preserve review gaps."""
import csv
from datetime import datetime, timezone
import json
import statistics
import subprocess
import sys

from common import ROOT, sha, write


def rows(name):
    with (ROOT / 'results' / name).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def time_summary(cost, column):
    values = [float(r[column]) for r in cost]
    assert len(values) == 12 and all(v > 0 for v in values)
    return {'median': statistics.median(values), 'min': min(values), 'max': max(values)}


def main():
    receipt = json.loads((ROOT / 'results/scoring_receipt.json').read_text(encoding='utf-8'))
    assert receipt['native_fits'] == 24
    models = {r['model']: r for r in receipt['model_summaries']}
    assert set(models) == {'CellOracle', 'MAP'}
    assert all(r['complete'] and r['completed_fits'] == 12 for r in models.values())
    assert not models['CellOracle']['accepted_for_primary_external_summary']
    queue = json.loads((ROOT / 'sources/dispatch_status.json').read_text(encoding='utf-8'))
    assert queue['counts'] == {'PENDING': 0, 'RUNNING': 0, 'COMPLETE': 24, 'REVIEW_REQUIRED': 0}
    # These entries describe completed native processes, not acceptance of their biology.
    assert all(j['status'] == 'COMPLETE' and j['exit_code'] == 0 for j in queue['jobs'])
    exited = json.loads((ROOT / 'sources/native_queue_completion_receipt.json').read_text(encoding='utf-8'))
    assert exited['matching_active_processes'] == 0 and not exited['signals_sent']
    subprocess.run([sys.executable, str(ROOT / 'reproduce.py')], check=True)
    subprocess.run([sys.executable, str(ROOT / 'code/write_progress_docs.py')], check=True)
    coverage = json.loads((ROOT / 'results/all24_coverage_summary.json').read_text(encoding='utf-8'))

    figures = ['EVN01_CellOracle_Tcf4_external_case', 'EVN02_MAP_external_chemical_contexts']
    for figure in figures:
        provenance = json.loads((ROOT / 'figures' / (figure + '_provenance.json')).read_text(encoding='utf-8'))
        assert provenance['complete_native_fits'] == 12 and provenance['vector_panels']
        for name, expected in provenance['source_sha256'].items():
            assert sha(ROOT / name) == expected, ('Stale figure source', figure, name)
        for extension in ['pdf', 'svg', 'png']:
            assert (ROOT / 'figures' / (figure + '.' + extension)).stat().st_size > 1000
        assert '<image' not in (ROOT / 'figures' / (figure + '.svg')).read_text(encoding='utf-8')
    visual = json.loads((ROOT / 'figures/visual_review.json').read_text(encoding='utf-8'))
    assert all(visual['figures'][name]['reviewed_at_full_and_reduced_size'] for name in figures)
    for name in figures:
        for relative, expected in visual['figures'][name]['artifact_sha256'].items():
            assert sha(ROOT / relative) == expected, ('Visual review refers to an older export', relative)

    fitrows = rows('fit_scores.csv')
    mapfits = [r for r in fitrows if r['model'] == 'MAP']
    native = []
    for row in mapfits:
        paths = list((ROOT / 'sources/native_fit_receipts/MAP_cpu/runs/budget' /
                      (row['dataset'] + '_MAP')).glob('repeat_c0_s' + row['seed'] + '/fit.json'))
        assert len(paths) == 1 and sha(paths[0]) == row['fit_sha256']
        native.append(json.loads(paths[0].read_text(encoding='utf-8')))
    cost = [r for r in rows('resource_costs.csv') if r['model'] == 'MAP']
    clocks = {c: time_summary(cost, c) for c in ['launch_to_exit_wall_seconds', 'training_seconds',
              'validation_seconds', 'inference_seconds', 'actual_feature_cache_access_seconds',
              'all_attempts_wall_seconds', 'peak_rss_kib']}
    budget_stops = sum(r['stop_reason'] == 'wall_time_budget_reached' for r in native)
    epochs = [int(r['epochs']) for r in native]
    steps = [int(r['steps']) for r in native]
    warmup = [int(r['warmup_steps']) for r in native]
    stopped_in_warmup = all(int(r['steps']) < int(r['warmup_steps']) for r in native)
    warmup_label = str(warmup[0]) if len(set(warmup)) == 1 else f'{min(warmup)}–{max(warmup)}'
    warmup_note = (f'全部仍在预定的{warmup_label}步学习率预热阶段。'
                   if stopped_in_warmup else '')
    by_unit = {}
    for r in rows('unit_scores.csv'):
        if r['model'] == 'MAP':
            value = by_unit.setdefault((r['unit'], int(r['seed'])), [[], []])
            value[0].append(float(r['model_mse'])); value[1].append(float(r['baseline_mse']))
    ratios = {key: statistics.mean(v[0]) / statistics.mean(v[1]) for key, v in by_unit.items()}
    units = sorted({key[0] for key in ratios})
    all_seed_better = sum(all(ratios[unit, seed] < 1 for seed in [11017, 22039, 33071]) for unit in units)
    seedrows = [r for r in rows('seed_scores.csv') if r['model'] == 'MAP']
    seed_table = '\n'.join(f"| {r['seed']} | {float(r['model_mse']):.6f} | {float(r['baseline_mse']):.6f} | {float(r['model_mse'])/float(r['baseline_mse']):.2f}× | {float(r['gain_percent']):.2f}% |" for r in seedrows)
    clock_table = '\n'.join(f"| {label} | {clocks[key]['median']:.2f} | {clocks[key]['min']:.2f}–{clocks[key]['max']:.2f} |" for label, key in [
        ('真实SE准备/缓存访问（含锁等待）', 'actual_feature_cache_access_seconds'),
        ('真实原生头更新', 'training_seconds'), ('原生验证', 'validation_seconds'),
        ('原生推理', 'inference_seconds'), ('成功启动至退出', 'launch_to_exit_wall_seconds'),
        ('含早期导入失败的全部尝试', 'all_attempts_wall_seconds')])
    recorded = datetime.now(timezone.utc).isoformat()
    report = f'''# 外部验证补充：本轮完成结果与待审核事项

记录时间：{recorded}。本报告关闭本轮可以执行的工作；CellOracle和RegVelo的具体材料问题留待审核。

## 可以汇报的结论

累积**{coverage['models_with_complete_external_scoring']}/24个模型有完整外部评测输出**，其中CellOracle的12套为全GEO探索性结果。按现有补充标准接纳到主外部结果汇总的是**{coverage['models_with_accepted_primary_external_scoring']}/24模型、{coverage['accepted_primary_native_fit_scores']}套评分**；包含探索性结果时共{coverage['completed_native_fit_scores']}套。接纳表示完成固定任务及输入要求的评测，不表示模型获得预测优势，也不表示所有研究都有同等强度的独立生物学重复。

满足既有“三个计算种子的整体MSE改善均超过1%”数值规则的主汇总模型仍为：{', '.join(coverage['models_meeting_numeric_rule'])}。种子是计算重复；不能作为独立供体或动物重复。各模型外部任务和数据不同，不直接按跨任务绝对MSE排一个总榜。

这五项也保留各自的原生范围：D-SPIN和scDiffusion仅支持已见条件生成结论，scVIDR对原研究数据的开发接触史单独披露。因此“数值规则通过”不统一等同于严格的未见条件泛化，详见[首轮已冻结报告](../研究进展报告_20261203.md)。

## MAP：12套原生适配已完成，固定CPU预算下没有可靠优势

GSE306429提供真实单细胞UMI：4个人类细胞系、每个2块ILD1培养板，共8板；固定两种已知HDAC抑制剂belinostat0.1μM、panobinostat0.01μM及24h。每板每条件32个真实细胞，共768细胞。完整细胞系轮流作测试、另一个作验证、其余两个训练，共4切分×3种子。板内药物和细胞不增加独立板数；这个任务不提供人类供体外推或未见药物验证。

使用完整原生预训练SE/MAP-KG编码器及每个切分/种子新初始化的原生扰动头，保留冻结的candidate0、学习率、联合损失、优化器、调度器和原生采样。训练RNA选择256输出基因，四候选强简单基线只在验证细胞系选择，全部选中“不变化”。没有新HPO、测试后换数据/硬件或增加预算。

| 计算种子 | 模型MSE | 强基线MSE | 模型/基线误差比 | MSE改善 |
| --- | ---: | ---: | ---: | ---: |
{seed_table}

误差比小于1表示优于强基线。按每板两个药物等权平均，**{all_seed_better}/{len(units)}块测试板在全部三个种子中优于基线**。所有负面结果保留。

**解释范围是固定CPU预算下的适配表现。** {budget_stops}/12套因原生1800秒预算结束，仅完成{min(epochs)}–{max(epochs)}个epoch、{min(steps)}–{max(steps)}次优化器更新；均未声称收敛。{warmup_note}冷特征编码计入预算，缓存复用仍扣除同样的记账成本。结果不能代表充分训练后的MAP性能上限，也不能从与旧数据不同的硬件运行中分离出纯数据集效应。“外部”指原15数据之外的任务匹配研究，未宣称完整排除了编码器全部预训练语料重叠。

## 实测计算成本

每套固定8个CPU线程；没有本轮GPU、能耗或价格测量。下表是12套拟合的中位数和全范围，单位秒，不是生物学置信区间。

| 时钟 | 中位数（秒） | 范围（秒） |
| --- | ---: | ---: |
{clock_table}

主进程峰值RSS中位数为{clocks['peak_rss_kib']['median']/1024**2:.2f}GiB，范围{clocks['peak_rss_kib']['min']/1024**2:.2f}–{clocks['peak_rss_kib']['max']/1024**2:.2f}GiB；它不是整机或完整进程树的总内存。成功任务墙钟包含载入、准备、训练和退出等开销，退出由调度器约每2秒观测；各部分时钟范围不同，不强行相加。首次CANN环境导入失败发生在优化器训练之前，日志保留，其实测墙钟单列进全部尝试成本。并行任务时间不相加解释为用户等待时间。

## CellOracle与RegVelo：两项具体审核

**CellOracle：12套数值冻结为探索性。** 全GEO数据的三种子整体改善为13.68%–14.82%，但2/4突变样本改善、2/4变差；原论文排除了低细胞量及异常WT，报告最终3WT/2KO。本轮包含作者排除的KO1/KO2等低库量输入，不能据此算正式独立验证通过。还需对应作者最终WT名单、真实窝别/批次、仅2个保留KO的设计范围，以及长TCF4异构体破坏和原生整TF置零之间的近似。没有看到测试结果后删样本或改跑。

**RegVelo：没有已核实可用的真实spliced/unspliced层，未训练。** 已定位5个WT的SRA容器约99.35GB，但原始reads重处理还受上述cohort和干预定义问题限制。另两组候选及Broad公开注释尚未补齐可追溯的重复/S/U。没有用总RNA虚构速度层，也不把输入缺失记为模型预测失败。详见[审核清单](REVIEW_QUEUE.md)及[候选证据](../candidate_checks_20261204/README.md)。

## 论文图与复现

| 图 | 核心结果 | 文件位置 |
| --- | --- | --- |
| EVG01：独立遗传扰动 | Atlas六模型、8只测试鼠、3种子，6模型均未满足整体优势规则；只有一个实验池 | [上一轮图目录](../genetic_followup_20261203/figures/README.md) |
| EVG02：性能与实测成本 | 六模型真实运行墙钟、推理和内存，和强基线比较 | [上一轮图目录](../genetic_followup_20261203/figures/README.md) |
| EVN01：CellOracle探索性案例 | 样本隔离、逐样本异质性、整体数值、实际CPU成本；作者排除的低库量库明确标识 | [本轮图目录](figures/README.md) |
| EVN02：MAP外部情境 | 完整细胞系留出、8板误差比、药物×情境热图、实际CPU成本 | [本轮图目录](figures/README.md) |

每张图保存Python、PDF、SVG、600dpi PNG及小尺寸预览和源数据。PDF/SVG为可编辑矢量输出，均已实际渲染并查看全尺寸和缩小图。

```powershell
python external_validation/native_completion_20261204/reproduce.py
python external_validation/genetic_followup_20261203/reproduce.py
```

标准库从冻结逐单位均值向量复算MSE、逐样本/药物评分和三种子汇总；完整训练重放另需真实RNA、原生环境和权重。原546/552、6套D045公平条件NA、4项原生NA、前105套外部评分及Atlas18套全部保持冻结。原研究最终公平性审计仍为待完成，本报告没有把本轮结束写成全项目或全部24模型验收。
'''
    (ROOT / 'PHASE_REPORT.md').write_text(report, encoding='utf-8')
    for name in ['README.md', 'CURRENT_STATUS.md']:
        document = ROOT / name
        text = document.read_text(encoding='utf-8')
        notice = '**本轮可执行工作已完成；CellOracle/RegVelo留待审核。** [完成报告](PHASE_REPORT.md)汇总最终结果、实测成本与论文图。\n\n'
        first, rest = text.split('\n\n', 1)
        if not rest.startswith(notice):
            document.write_text(first + '\n\n' + notice + rest, encoding='utf-8')
    # Replace only the marked navigation block; preserve the first round verbatim below it.
    entry = ROOT.parent / 'CURRENT_STATUS.md'
    text = entry.read_text(encoding='utf-8')
    start = '<!-- LATEST_FOLLOWUP_START -->'; end = '<!-- LATEST_FOLLOWUP_END -->'
    assert text.count(start) == text.count(end) == 1
    before, rest = text.split(start); _, after = rest.split(end)
    latest = f'''\n**2026-12-04后续轮次：可执行工作已完成，待审核项保留。** MAP12套和Atlas六模型18套已完成；CellOracle12套为探索性。累计{coverage['models_with_complete_external_scoring']}/24模型有完整输出，其中{coverage['models_with_accepted_primary_external_scoring']}/24按现有补充标准接纳。CellOracle样本QC及RegVelo真实S/U留待审核。[最终汇报与图表](native_completion_20261204/PHASE_REPORT.md)；[审核清单](native_completion_20261204/REVIEW_QUEUE.md)。下文仅是首轮15模型105套的历史记录。\n'''
    entry.write_text(before + start + latest + end + after, encoding='utf-8')
    frozen = [ROOT / 'protocol/design.json', ROOT / 'protocol/CellOracle_QC_review_disposition.json',
              ROOT / 'results/scoring_receipt.json', ROOT / 'results/score_vectors.json.gz',
              ROOT / 'results/all24_model_coverage.csv', ROOT / 'PHASE_REPORT.md']
    frozen.append(ROOT / 'sources/native_queue_completion_receipt.json')
    frozen += sorted((ROOT / 'results').glob('*_scores.csv')) + [ROOT / 'results/resource_costs.csv']
    frozen += sorted((ROOT / 'figures/source_data').glob('*.csv'))
    frozen += sorted((ROOT / 'figures').glob('*_provenance.json')) + [ROOT / 'figures/visual_review.json']
    closeout = {
        'status': 'FEASIBLE_WORK_COMPLETED_REVIEW_PENDING', 'recorded_utc': recorded,
        'scope': 'December4 model-matched native completion only',
        'native_fits_complete': 24, 'MAP_native_fits': 12, 'CellOracle_exploratory_fits': 12,
        'models_with_accepted_primary_external_scoring': coverage['models_with_accepted_primary_external_scoring'],
        'primary_accepted_fit_scores': coverage['accepted_primary_native_fit_scores'],
        'all_output_fit_scores_including_exploratory': coverage['completed_native_fit_scores'],
        'models_requiring_user_review': coverage['remaining_models'],
        'MAP_numeric_rule_pass': models['MAP']['numerical_rule_pass'],
        'MAP_budget_stops': budget_stops, 'MAP_convergence_claim': False,
        'MAP_warmup_steps': warmup, 'MAP_all_fits_stop_during_warmup': stopped_in_warmup,
        'CellOracle_accepted_for_primary_external_summary': False,
        'RegVelo_training_started': False, 'new_queue_pending': 0, 'new_queue_running': 0,
        'offline_per_unit_vector_reproduction': 'PASS_24_NATIVE_FITS',
        'figures': figures, 'original_546_snapshot_modified': False,
        'previous_105_external_scores_modified': False, 'atlas_18_scores_modified': False,
        'original_final_fairness_audit': 'PENDING', 'whole_project_acceptance_claim': False,
        'full_training_replay_packaged': False,
        'frozen_sha256': {p.relative_to(ROOT).as_posix(): sha(p) for p in frozen},
    }
    write(ROOT / 'closeout.json', closeout)
    (ROOT / 'ACTIVE_HANDOFF.md').write_text(f'''# Native completion handoff: executable phase finished

Recorded UTC: {recorded}. User requested feasible work to continue and unresolved items to await review.

- This new-root queue has0 pending and0 running jobs; all24 native fits have terminal successful-process receipts. This is12 MAP fits plus12 exploratory CellOracle fits, not24 accepted models.
- Cumulative output coverage: {coverage['models_with_complete_external_scoring']}/24 models; primary-summary acceptance: {coverage['models_with_accepted_primary_external_scoring']}/24, {coverage['accepted_primary_native_fit_scores']} fits. Total including exploratory: {coverage['completed_native_fit_scores']} fits. See `PHASE_REPORT.md`, `closeout.json` and `results/all24_model_coverage.csv`.
- MAP: all12 fixed CPU-budget fits scored, replayed and rendered. Budget stops and lack of convergence are explicit. No test-driven HPO/backend/data/budget change.
- CellOracle: all12 all-GEO numeric outcomes retained, **exploratory, not primary accepted**. Original-paper sample QC, final WT mapping, only2 retained KO and long-TCF4-isoform approximation await user review. Do not re-promote the positive aggregate or filter/refit post hoc.
- RegVelo: real S/U not verified; no training or99.35GB raw-read branch started. Concrete input/replicate evidence is in `REVIEW_QUEUE.md` and the candidate-check directory.
- Two figures each include Python/PDF/SVG/PNG/source tables, visual inspection and hashes. Standard-library score replay passes24 fits and all unit/condition scores.
- The original546 scores,6 D045 fair-condition NA,4 native NA, prior105 external andAtlas18 scores stay frozen. Original final fairness audit remainsPENDING. Sample efficiency/Soskic/D065/old queues/Qwen/automations are not resumed.
- Current Git revision and remote status should be read from Git; no hard-coded previous checkpoint should trigger retraining. Normal Git push can be unreliable; the ignored `tmp/publish_exact_git_objects.py` is a TLS-verified, non-force official-API transport that preserves exact local blob/tree/commit IDs and never saves credentials.

Next user-facing step is review of the two material/design gaps. Offline scoring and figure regeneration are safe and do not start training. Do not reopen large downloads or native fits without a new user instruction addressing those gaps.
''', encoding='utf-8')
    print(json.dumps({k: closeout[k] for k in ['status', 'native_fits_complete',
                      'models_with_accepted_primary_external_scoring', 'models_requiring_user_review']}))


if __name__ == '__main__':
    main()
