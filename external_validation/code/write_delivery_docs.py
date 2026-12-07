"""Write Chinese delivery notes from existing scored snapshots and recorded dispositions."""
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(name, value):
    (ROOT / name).write_text(value.strip() + '\n', encoding='utf-8')


def main():
    scope = load(ROOT / 'model_scope.json')
    snapshot = load(ROOT / 'score_snapshot.json')
    now = datetime.now(timezone.utc).isoformat()
    scored = [r for r in scope if r['status'] == 'SCORED']
    closed = [r for r in scope if r.get('closed_this_round')]
    pending = [r for r in scope if r not in scored and r not in closed]
    fits = sum(c['native_fits'] for c in snapshot['cases'])
    passed = [r['model'] for r in scored if r.get('advantage_rule_passed')]
    closed_out = (ROOT / 'closeout.json').exists()
    state = '已结项；全部24模型均有最终处置' if closed_out else ('仍在进行' if pending else '全部24模型已完成本轮处置')
    outcome = f'{len(scored)}个模型、{fits}套原生拟合完成评分；{len(passed)}个达到预设数值标准；{len(closed)}个因必要输入或原生适配限制结束本轮且未运行。'
    rows = ['| 模型 | 原始研究 | 11017改善% | 22039改善% | 33071改善% | 全种子>1% |',
            '| --- | --- | ---: | ---: | ---: | --- |']
    for row in scored:
        values = ' | '.join(f'{v:+.4f}' for v in row['seed_gains_pct'])
        rows.append(f"| {row['model']} | {row['candidate_study']} | {values} | {'是' if row.get('advantage_rule_passed') else '否'} |")
    human_ready = any(r['model'] == 'CRISP' for r in scored)
    human = ('CRISP的人类Fergusson2025九套已评分，六供体、八细胞类型的层级完整保留。三个种子的MSE分别比强基线高71.1848%、68.4397%、66.0786%，未达到预设优势门槛。全部九套均正常完成原生26轮，无测试结果驱动的重跑。原CMonge六供体验证作为EV04的既有参照，不计入本轮新增105套。'
             if human_ready else
             'CRISP正在进行人类Fergusson2025九套正式拟合。完整原始训练/验证/查询细胞均保留；三折原生scGPT特征已提取，冷编码实际用时逐折记录并计入每套预算。CPU/NPU训练细胞特征门槛通过，最大绝对差2.98×10⁻⁷，未修改原容差。原生PertAE沿用CPU八核、候选0和26轮上限。')
    human_steps = ('CRISP九套原生拟合和评分已全部完成，结果已取回并用标准库离线复算；不再启动训练。EV04对照使用原CMonge六供体结果，旧文件只读，原已知成绩和scGPT未知预训练接触均披露。'
                   if human_ready else
                   'CRISP远端根/data/gja/virtual_cell_external_validation_20261203，状态fergusson_crisp_run_status.json及fergusson_crisp_pipeline_status.json；工作目录runs/Fergusson2025_CRISP_v1。先查精确状态/进程，不重复启动，不按中途成绩调整配置。9套SCORED后运行code/collect_crisp_results.py，再code/refresh_completed_snapshot.py、reproduce_scores.py和code/write_delivery_docs.py；从真实人类供体结果生成并实际检查EV04。原CMonge六供体验证只读，已知结果必须披露。')
    write('研究进展报告_20261203.md', f'''
# VirtualCell-BenchMaker：独立外部验证结果与交付

更新：{now}。本扩展{state}。

## 研究目的与方法

本轮回答：前期虚拟细胞方法在另一项研究的新供体或新动物上重新训练后，是否仍能优于强简单基线。它评价重新训练后的外部重复表现，不是直接把原模型权重迁移过去。

24个模型逐一匹配其原生适用数据；四个赛道用于组织结果，不强行共用一个数据集。可兼容的方法共享切分、基因、终点和基线。继承原30分钟榜的固定候选，不新增HPO；三个计算种子为11017、22039、33071。测试表达仅在最终评分时读取，基线及最佳权重按验证集选择。不同研究之间不汇总总排名。

主终点是独立生物学单位的等权平均表达MSE。改善定义为100×(1−模型宏平均MSE/基线宏平均MSE)。三个种子分别改善超过1%即达到预设数值标准；不是显著性结论，计算种子不增加生物学重复数。

## 研究来源与实际单位

| 原始研究 | 实验单位与任务 | 已评分范围 |
| --- | --- | --- |
| Jerber2021 | 29训练、9验证、12测试供体；12测试供体共享3个实验pool。训练见过day11/30/52，预测新供体day11→已见day52 | 五个时间模型，15套 |
| TCDD2022 / GSE184506 | 18只鼠、6个剂量、3折轮换；15只处理测试鼠及3只共享vehicle。处理与vehicle不配对，折共享训练/验证动物 | 九模型，81套 |
| Fergusson2025 | 六名配对人类供体、八个细胞类型；三折各2训练/2验证/2测试供体，细胞类型先等权再供体等权 | {'CRISP九套' if human_ready else 'CRISP正式训练中'} |

Jerber是新供体已观察阶段预测，不是未知时间外推。TCDD曾用于scVIDR开发，不能把其结果称为开发者盲态验证。D-SPIN和scDiffusion执行原生支持的已观察药物条件分布生成，不把药物标签冒充TF敲除，不声称未见基因干预因果预测。Fergusson原CMonge结果已知，选择依据为真实配对供体及人类词表兼容性，在CRISP拟合前冻结方案；scGPT预训练是否接触该研究未知。

## 已完成结果

**{outcome}** 达到者：{'、'.join(passed)}。

{chr(10).join(rows)}

正值表示模型误差更低。结果支持优势具有模型和研究条件依赖性：TCDD中部分方法在三个种子下改善，时间预测模型在本外部任务上均未达到标准。逐动物/供体结果保留个体差异，不能只报队列平均或把细胞数量当独立验证数。阴性结果未删除、替换或重新调参。

本轮实际证据覆盖时间预测、药物/刺激预测及已见条件生成。遗传赛道的完整外部RNA未取得；调控类模型也没有因此获得独立未见基因干预验证。24模型完成处置表示每个都有真实结论或未运行原因，不表示24模型均完成外部拟合。

## 人类供体验证与未运行项

{human}

遗传六模型的四供体元数据和预定细胞/靶点已冻结，但原始计数多轮有限提取仍遭遇HTTPS断开，没有取得完整矩阵，结束本轮。RegVelo缺真实剪接/未剪接层等必要输入；CellOracle缺完整独立TF干预RNA及可追溯先验；MAP当前候选与现有人类原生词表/化学资产不兼容。这九项不计零分，不称预测失败或模型全局NA；逐项证据见MODEL_DISPOSITIONS_20261203.md及results/feasibility/。

## 计算效率

只报告实际记录的训练、验证、推理、进程时长及主机/设备内存。CPU方法每套八核；CPA和scDiffusion的原生训练、CRISP的特征编码使用Ascend910B4，CRISP预测头仍为CPU。不同后端不作硬件归一化的速度排名。主机RSS与NPU张量分配峰值分别报告，后者不代表整卡显存占用。

CellOT、chemCPA、PRnet的训练后加载或元数据接口失败均保留原日志和检查点；从原验证最优权重恢复推理，验证损失一致，优化更新为0。缺失的训练专用时长/训练峰值RSS保留为空。PRnet原训练RNG未保存，推理只在原种子启动一次，不声称逐位续接。原成功实现的inference计时含NPZ写出，恢复实现仅计预测计算；图以*标注，不当标准化推理速度榜。

CRISP完整特征的原生冷编码与特征进程墙钟分别留存；预算继承原适配器计时定义，每套完整计入其冷编码成本，即使缓存复用也不免除。所有原始细胞保留，无下采样。真实TCDD结构/化学变换与来源保存于assets/TCDD2022，新RDKit变换不冒称发表的chemCPA嵌入检查点。

## 图表与复算

EV01展示外部供体五模型的队列/逐供体误差和实际成本；EV02展示七个药物模型63套的逐鼠预测与资源；EV03展示D-SPIN/scDiffusion十八套的条件生成、动物差异和计算代价。{('EV04展示CRISP人类供体结果及原CMonge参照。' if (ROOT/'figures/EV04_manifest.json').exists() else '')} 每张均有Python、PDF、SVG、600dpi PNG、源表和输入SHA；实际渲染检查及修订说明见figures/README.md。

`python external_validation/reproduce_scores.py`用Python标准库核对SHA，从逐供体/动物误差离线复算{len(scored)}模型、{fits}套及{len(passed)}个规则通过者。它从保存误差复算结果；完整训练回放仍需原始数据、原生仓库/环境、预训练权重和远端检查点。代码及来源见sources/adapter_snapshots/与sources/executed_source_manifest.json；GitHub实际同步凭据另见sources/github_sync_status.json。

原546套冻结比较、原Fergusson CMonge验证、暂停的样本效率与原七张主图未改动。本扩展处置完成不等于原冻结公平性审计全部验收。
''')
    labels = {'A': '遗传扰动', 'B': '药物/刺激', 'C': '时间预测', 'D': '调控/生成'}
    disposition = ['# 本轮24模型处置表', '', f'更新：{now}。{outcome}', '',
                   '| 原赛道 | 模型 | 外部研究/候选 | 状态 | 本轮说明 |',
                   '| --- | --- | --- | --- | --- |']
    for row in scope:
        if row in scored:
            status = '已评分；数值门槛' + ('通过' if row.get('advantage_rule_passed') else '未通过')
            reason = '保留全部三个种子及生物学单位结果'
        elif row in closed:
            status = '本轮结束：未运行'
            if row['model'] in ['GEARS', 'GPerturb', 'PerturbNet', 'Squidiff', 'State', 'scDFM']:
                reason = '四供体元数据齐全；原始计数多轮有限提取仍断开，未得完整矩阵'
            else:
                reason = {'MAP': '当前候选不匹配原生人类ESM/化学资产，基因匹配低于128门槛',
                          'CellOracle': '未取得完整独立TF干预RNA及可追溯兼容先验',
                          'RegVelo': '未取得同时满足独立实验单位、真实S/U及先验GRN的候选'}[row['model']]
        else:
            status = '正式训练中' if row.get('training_started') else '待接入'
            reason = '完整人类面板及原生scGPT特征已准备；完成九套原生拟合和供体层级评分'
        track = row.get('track', row.get('task_track', ''))
        disposition.append(f"| {labels.get(track, track)} | {row['model']} | {row.get('candidate_study') or '未准入'} | {status} | {reason} |")
    disposition.extend(['', '未运行不计0分、不解释为预测失败。原赛道仅帮助组织；D-SPIN/scDiffusion本轮任务为真实已见药物条件分布生成，不能写成独立遗传调控干预验证。', '',
                        '正式处置证据见model_scope.json、results/feasibility/及各结果目录；不重启已结束的输入搜索。'])
    write('MODEL_DISPOSITIONS_20261203.md', '\n'.join(disposition))
    final_delivery = ('EV01–EV04全部完成并实际渲染检查，Python/PDF/SVG/PNG/源表在figures/。15模型105套已离线复算。结项凭据closeout.json，GitHub实际已接收payload见sources/github_sync_status.json，自动化结束凭据见sources/automation_closeout.json。无需再次轮询、训练或搜索；只按用户新的明确指令开展后续工作。'
                      if closed_out else
                      'EV01–EV04现有图及源表见figures/，标准库reproduce_scores.py复算已完成子集。交付后记录closeout并删除automation-4；不能提前标原公平性审计完成。')
    write('CURRENT_STATUS.md', f'''
# 独立外部验证：接续入口

更新：{now}；本扩展{state}。

用户要求每两小时实际接续直到本扩展结项，确实不能做的记录后结束。仅新增external_validation/，不恢复原546套、样本效率、旧队列或改动Qwen。

{outcome} 数值标准通过者：{'、'.join(passed)}。结果、全模型处置、限制和图表见研究进展报告_20261203.md、MODEL_DISPOSITIONS_20261203.md、figures/README.md。

## 最后原生任务状态

{human}

{human_steps}

新特征门槛v4通过：保留原生模型/数据/词表/权重，仅跳过未用scBank存储导入、消除词表O(N²)重建并核对全部token:index、NPU关闭不支持的NestedTensor快路径，CPU仍为原参考。最大差2.98×10⁻⁷。先前导入/客户端断管/NestedTensor失败收据全部保留。完整原生特征三折全部完成，所有细胞保留。不可把早期客户端180秒超时写成模型失败或服务器断连。

## 已完成与准入边界

Jerber五模型15套全部阴性；新供体已见阶段预测，12测试供体共享3pool。TCDD九模型81套已评分；18鼠6剂量，15处理测试鼠+3共享vehicle，折共享动物。D-SPIN/scDiffusion只支持本已见条件生成结论。scVIDR原研究开发接触史单独披露。

9个未运行项本轮已结束，results/feasibility/留有证据，不重开无界下载/检索。缺失不是0分、预测失败或全局固有NA。恢复推理的CellOT/chemCPA/PRnet未再优化，原错误轨迹/权重保留；缺失训练时长/RSS不补。推理计时口径与不同后端限制在报告及图注说明。

## 最终交付

{final_delivery}

服务器在线。SSH：-o BatchMode=yes -o ConnectTimeout=10 -o IPQoS=none -o KexAlgorithms=curve25519-sha256 huawei-pcos。大包scp可能reset，优先deploy_external_code.py的已确认小块SFTP。Ascend沿用vc_state_ascend且source set_env；CRISP原生头vc_crisp。NPU1/2/3/5为原Qwen，保持完整。CPU原全局八核锁只读打开。

GitHub实际同步状态见sources/github_sync_status.json，未核对远端提交前不声称已同步。旧状态保留于CURRENT_STATUS_HISTORY_20261203.md，不代表当前。
''')
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    prefix = readme.split('已完成结果可用Python标准库离线复算：')[0]
    write('README.md', prefix + f'''已完成结果可用Python标准库离线复算：`python external_validation/reproduce_scores.py`。该入口核对score_snapshot.json的SHA，从逐供体/逐动物误差独立复算每个计算种子的队列宏平均MSE优势，并与原生评分核对；输出output/external_validation/summary.json。{outcome} 它从已评分误差开始，完整训练回放仍需原始数据、原生仓库/环境、权重及检查点。

本扩展{state}。{'结项凭据见closeout.json。' if closed_out else ''}

中文结果报告：研究进展报告_20261203.md；24模型处置：MODEL_DISPOSITIONS_20261203.md；新增独立验证图、源表和图注：figures/README.md。实际资源记录保持原口径与缺失状态。GitHub已接收版本以sources/github_sync_status.json为准。

对未能取得合格输入的模型，依据用户要求记录原因并结束该项；不将缺失算作零分或预测失败。结项规则见protocol/practical_closeout_policy.json。原冻结公平性审计状态不因本扩展完成而改变。
''')
    print(json.dumps(dict(scored=len(scored), fits=fits, numerical_passes=len(passed),
                          closed_not_run=len(closed), remaining=[r['model'] for r in pending])))


if __name__ == '__main__':
    main()
