"""Render only the derived result summary; no raw predictions are imported."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
LABELS = {'single_X1': '最强单模型', 'previous_verified': '上轮已验证配方',
          'previous_best': '恢复权重后的旧最优配方', 'selected': '加入新模型后的冻结候选'}

def main():
    summary = json.loads((OUT/'derived_summary.json').read_text())
    assert summary['status']=='completed'
    metrics = summary['metrics']
    lines = ['# WBF 扩展验证结果（2026-10-23）', '',
             f"本轮纳入 {summary['source_count']} 个模型，完成 {summary['candidates']} 个不同配方的搜索；最终配方通过严格来源校验。", '',
             '保留原来的四类各前三名，新增 YOLO26m/s 各三个种子；未修改原始标注、训练实验或保存的推理设置。', '',
             '## 新推理比较', '',
             '| 方案 | 搜索 AP（563图） | 复核 AP（437图） | 完整验证 AP（1000图） | AP50 | AP75 | AP_S | AP_M | AP_L |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, values in metrics.items():
        full=values['full']
        row=[values['search']['AP'],values['confirm']['AP']]+[full[k] for k in ['AP','AP50','AP75','AP_small','AP_medium','AP_large']]
        lines.append('| '+LABELS.get(name,name)+' | '+' | '.join(f'{v:.9f}' for v in row)+' |')
    selected=summary['exported_recipe_name']
    exported=metrics[selected]['full']['AP']
    old=metrics['previous_best']['full']['AP']
    single=metrics['single_X1']['full']['AP']
    lines += ['', f"新候选通过对旧最优配方的搜索/复核双区检查：{summary['new_candidate_accepted']}。", '',
              f"最终采用：{LABELS.get(selected,selected)}，完整验证 AP={exported:.9f}。相对当前新推理旧最优差值 {exported-old:+.9f}（{100*(exported-old):+.4f} 个百分点）；相对最强单模型差值 {exported-single:+.9f}（{100*(exported-single):+.4f} 个百分点）。", '',
              '最终配方：', '', '```json', json.dumps(summary['exported_recipe'],ensure_ascii=False,indent=2), '```', '',
              '## 新模型的单模型指标', '', '| 模型 | seed | 完整验证 AP |', '|---|---:|---:|']
    for row in summary['single_AP']:
        if row['source'][0] in 'MS':
            lines.append(f"| YOLO26{row['source'][0].lower()} | {row['seed']} | {row['AP']:.9f} |")
    lines += ['', '## 来源与验证边界', '',
              '恢复的 T2/R1 旧 checkpoint 链接指向旧 HPC，使用迁移目录中对应历史 final 推理的 epoch_50.pth，未改用训练 best 权重。', '',
              '恢复的两组模型在当前环境中新旧预测有小幅差异，因此旧预测预搜索在冻结前终止并归档；最终搜索改用八组本轮新验证预测，原已验证模型复用前核对当前权重与推理记录。只有全部输入指纹未变的预搜索候选可复用。', '',
              'T1/T3/R2 的历史预测仅用于候选探索，未进入最终配方；最终11个来源均具有完整 val/test 权重、元数据、预测指纹与有效推理设置记录。', '',
              '六个 YOLO26m/s 的新验证预测与各自历史预测完全一致；恢复的 DETR/Faster R-CNN 并非数值完全一致，因此不能直接把历史 0.900310 当成本轮重推结果。', '',
              '所有参数只根据搜索 AP 选择，在 frozen.json 保存后才查看复核和完整验证指标。课程验证集已多次用于 checkpoint、来源和融合选择，因此复核并非独立测试；此处没有竞赛测试准确率结果。', '',
              'GPU 推理在服务器 GPU7 顺序执行，单进程显存上限 10%；CPU 搜索最多8进程。原始预测、模型配置、权重、审计和 CSV 均保留在服务器，本地只保存此汇总。', '',
              '## 服务器产物', '',
              f"- CSV：`{summary['submission']['path']}`", f"- CSV 行数：{summary['submission']['validation']['rows']}；检测数：{summary['submission']['validation']['detections']}。",
              f"- CSV 与融合 JSON 一致：{summary['submission']['csv_matches_json']}；未上传竞赛系统。", f"- CSV SHA256：`{summary['submission']['sha256']}`。", '',
              '服务器证据目录：`/home/sujunhang/ego_detection/outputs/analysis/20261023_expanded_wbf/`。', '',
              '包含 report.md、provenance.json、search_sources.json、frozen.json、inference_audit.json、search_results.csv、confirmation/、selected/；历史预搜索保存在 historical_preliminary/，不混入本轮最终候选计数。', '']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n')
    print('Local derived report written.')

if __name__=='__main__':
    main()
