"""Create a compact, derived report; never transfer source prediction payloads."""
import csv
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

ROOT = Path('/home/sujunhang/ego_detection')
OUT = ROOT / 'outputs/analysis/20261023_expanded_wbf'

def main():
    while True:
        state = json.loads((OUT / 'final_status.json').read_text())
        if state['status'] == 'failed':
            raise RuntimeError(state.get('error'))
        if state['status'] == 'completed':
            break
        time.sleep(20)
    summary = json.loads((OUT / 'summary.json').read_text())
    sources = json.loads((OUT / 'sources.json').read_text())
    rows = json.loads((OUT / 'search_results.json').read_text())
    lines = ['# 恢复权重与 YOLO26m/s 的 WBF 扩展验证（2026-10-23）', '',
             f"本轮纳入 {summary['source_count']} 个模型，探索 {summary['candidates']} 个不同 WBF 配方。全部原始预测和运行产物保留在服务器。", '',
             '源模型保留原先的 X1/X2/X3、L1/L2/L3、T1/T2/T3、R1/R2/R3，新增 YOLO26m/s 的 42、2077、3407 三个种子。', '',
             '恢复权重目录的旧 checkpoint 链接仍指向 HPC；实际使用迁移目录中的原 epoch_50.pth（对应历史推理使用的 final checkpoint），没有改用 best checkpoint 或修改历史实验。', '',
             '按 group_id 沿用 seed=3407 的 563 张搜索图、437 张复核图。所有模型成员、IoU、阈值、置信度规则与权重只根据搜索 AP 调整；frozen.json 写入后才查看复核和完整验证指标。', '',
             '这些课程验证图此前已参与 checkpoint、模型来源和多轮融合选择；复核集不是全新独立测试集。', '',
             '## 单模型精确排名', '', '| 来源 | seed | 完整验证 AP | 运行目录 |', '|---|---:|---:|---|']
    for row in summary['single_metrics']:
        lines.append(f"| {row['source']} | {row['seed']} | {row['full']['AP']:.9f} | `{row['run']}` |")
    lines += ['', '## 冻结配方的新推理评估', '',
              '| 方案 | 搜索 AP | 复核 AP | 完整验证 AP | AP50 | AP75 | AP_S | AP_M | AP_L |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, row in summary['results'].items():
        metrics = row['metrics']
        values = [metrics['search']['AP'], metrics['confirm']['AP']] + [metrics['full'][key] for key in ['AP', 'AP50', 'AP75', 'AP_small', 'AP_medium', 'AP_large']]
        lines.append('| ' + name + ' | ' + ' | '.join(f'{value:.9f}' for value in values) + ' |')
    lines += ['', f"新增配方是否通过对旧最优的搜索/复核双区检查：{summary['new_candidate_accepted']}。", '',
              '最终导出配方：', '', '```json', json.dumps(summary['exported_recipe'], indent=2), '```', '',
              '## 新推理来源检查', '', '| 模型 | 验证预测与历史数值是否完全一致 |', '|---|---|']
    for name, row in summary['new_validation_audits'].items():
        lines.append(f"| {name} | {row['value_identical_to_historical']} |")
    lines += ['', '原有已验证模型先检查当前权重、元数据、预测指纹再复用；新增来源做独立验证推理，最终配方与旧最优配方所需来源补齐独立测试推理。val/test 权重与有效推理参数匹配，原实验和原始数据未修改。', '',
              '## 产物与检查', '', f"- CSV：`{summary['submission']['path']}`", f"- 行数：{summary['submission']['validation']['rows']}；检测数：{summary['submission']['validation']['detections']}。",
              f"- CSV 与融合 JSON 一致：{summary['submission']['csv_matches_json']}。", f"- CSV SHA256：`{summary['submission']['sha256']}`。", '- 未向竞赛系统上传提交。', '',
              '完整证据：sources.json、single_results.json、各阶段 *_plan.json / *_results.json、frozen.json、inference_audit.json、fresh/、confirmation/、selected/。']
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n')
    with (OUT / 'search_results.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'search_AP', 'sources', 'weights', 'iou_thr', 'skip_box_thr', 'conf_type'])
        for row in rows:
            recipe = row['spec']
            writer.writerow([row['id'], row['search']['AP'], ','.join(recipe['sources']), json.dumps(recipe['weights']), recipe['iou_thr'], recipe['skip_box_thr'], recipe['conf_type']])
    scripts = list(OUT.glob('*.py')) + [OUT / 'code/src/ego_detection/ensemble.py', OUT / 'code/scripts/explore_model_ensemble.py']
    provenance = dict(python=platform.python_version(), packages={n: importlib.metadata.version(n) for n in ['numpy', 'pycocotools', 'ensemble-boxes']},
                      code_sha256={str(path.relative_to(OUT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in scripts},
                      metadata_sha256={s: hashlib.sha256((ROOT / f'resource/data/{s}.json').read_bytes()).hexdigest() for s in ['val', 'test']},
                      source_prediction_sha256={name: row['prediction_sha256'] for name, row in sources.items()}, prediction_payload_location='server only')
    (OUT / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    # This report contains only derived metrics, source identifiers and recipes.
    # It deliberately omits raw boxes, training configs, weights, and full manifests.
    derived = {key: summary[key] for key in ['status', 'candidates', 'source_count', 'new_candidate_accepted', 'exported_recipe_name', 'exported_recipe', 'submission', 'warning']}
    derived['metrics'] = {name: row['metrics'] for name, row in summary['results'].items()}
    derived['single_AP'] = [{'source': row['source'], 'seed': row['seed'], 'AP': row['full']['AP']} for row in summary['single_metrics']]
    derived['new_validation_matches'] = {name: row['value_identical_to_historical'] for name, row in summary['new_validation_audits'].items()}
    (OUT / 'derived_summary.json').write_text(json.dumps(derived, indent=2) + '\n')
    print('REPORT_COMPLETED', flush=True)

if __name__ == '__main__':
    main()
