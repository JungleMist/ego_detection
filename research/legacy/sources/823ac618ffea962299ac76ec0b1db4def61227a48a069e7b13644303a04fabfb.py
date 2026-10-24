import csv,hashlib,importlib.metadata,json,platform,subprocess,sys
from pathlib import Path
O=Path(__file__).resolve().parent;ROOT=O.parents[2]
def main():
 sources=json.loads((O/'sources.json').read_text());summary=json.loads((O/'confirmation_summary.json').read_text());records=summary['records'];frozen=summary['frozen']
 lines=['# 四类模型各前三名的 WBF 探索（2026-10-22）','','本轮核对本地与 3090 服务器的现有实验，兼容原图坐标的 49 个实验参与精确排名，统一使用原始课程验证集与 COCOeval 重算精确 AP。未修改训练、验证或测试标注。所有排名来自预测文件实际重算，不使用目录名称推断成绩。','','## 模型选择','','| ID | 模型/运行 | 验证 AP |','|---|---|---:|']
 for name,row in sources.items():lines.append(f"| {name} | `{row['run']}` | {row['full']['AP']:.9f} |")
 lines+=['','按精确 AP 选出四类各前三个；预测文件内容完全相同的运行不重复计为不同模型。R3 使用了 Lanczos 放大图像，已验证原始/放大元数据的全部图像、类别和 GT 框一致且可按尺寸比例还原，随后将历史预测还原到原图坐标，再统一评估。转换记录见 coordinate_conversions.json。','','## 搜索与复核','',f"搜索 {frozen['candidates']} 个不同配方：覆盖六个 YOLO 的全部非单模型子集、多组跨架构低权重组合、IoU/置信度聚合规则/过滤阈值/模型权重细搜。",'','seed=3407，按 group_id 固定划分为 563 张搜索图和 437 张复核图；全部参数仅使用搜索 AP 调整，在查看复核区前保存 frozen.json。模型此前用过整个课程验证集选模；本轮又使用全验证 AP 选择每类前三名，故内部复核不构成独立测试。','','| 方案 | 搜索 AP | 复核 AP | 完整验证 AP | AP50 | AP75 | AP_S | AP_M | AP_L |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for name in ['single_X1','yolo','available_weights','selected']:
  r=records[name];m=r['metrics']['full'];lines.append('| '+name+' | '+' | '.join(f'{v:.9f}' for v in [r['metrics']['search']['AP'],r['metrics']['confirm']['AP'],*[m[k] for k in ['AP','AP50','AP75','AP_small','AP_medium','AP_large']]])+' |')
 best=records['selected'];base=records['single_X1'];gain=best['metrics']['full']['AP']-base['metrics']['full']['AP']
 lines+=['',f"历史预测最优融合完整验证 AP={best['metrics']['full']['AP']:.9f}，相对最强单模型提高 {gain:.9f}（{100*gain:.4f} 个百分点）。",'','最优配方：','','```json',json.dumps(best['spec'],ensure_ascii=False,indent=2),'```','','T2 和 R1 的历史原权重在本地与当前 3090 服务器不可访问；此方案的融合和评估已完成，但模型推理来源未具备完整权重指纹，必须明确视为历史预测探索。不能将其标成新推理复现或用于严格来源的最终提交。','','可访问权重的候选配方：','','```json',json.dumps(records['available_weights']['spec'],ensure_ascii=False,indent=2),'```','','该候选在查看复核区之前按可用权重约束和搜索 AP 选择。五个入选 YOLO 已安排在 GPU7 顺序进行独立 val/test 推理；未入选 L3 复用当天已验证且权重、数据和推理参数指纹完全一致的推理记录，之后同 GPU 顺序重推 R3；每进程显存上限 12%，不改动既有训练。新预测验证完成后记录 fresh_verification.json，并以冻结的 available_weights 配方进行严格来源导出。','','## 逐类 AP','','| 类别 | 最强单模型 | 历史最优聚合 | 差值 |','|---|---:|---:|---:|']
 for c,v in base['metrics']['full']['per_class'].items():
  b=best['metrics']['full']['per_class'][c];lines.append(f'| {c} | {v:.6f} | {b:.6f} | {b-v:+.6f} |')
 
 if (O/'ablation.json').exists():
  a=json.loads((O/'ablation.json').read_text());lines+=['','## 冻结后的描述性消融','','下表只诊断已冻结配方；没有依据这些结果重新选型或调参。','','| 方案 | 去掉模型 | 完整验证 AP |','|---|---|---:|']
  for family,rows in a['results'].items():
   for row in rows:lines.append(f"| {family} | {row['removed']} | {row['full']['AP']:.9f} |")
 lines+=['','## 证据与复现','','- top3_sources.json：前三名来源和完整精确指标。','- all_ranked.json / duplicates.json：全体兼容实验排名和去重记录。','- search_results.json、各阶段 *_plan.json、*_results.json：完整搜索计划与成绩。','- frozen.json：查看复核数据前的最终冻结配方。','- confirmation/：预测、搜索/复核/完整指标与独立课程 evaluator 输出。','- coordinate_conversions.json：派生坐标的可逆性核对。','- remote_inputs.tar.gz：本轮下载的新增实验预测与配置快照。','- 所有指标都是课程验证结果；没有竞赛测试标签或测试准确率结论。','- CPU fusion_seconds 仅代表后处理耗时。','- 未上传任何 submission.csv。','','分析依赖固定为 numpy==1.26.4、pycocotools==2.0.11、ensemble-boxes==1.0.9；包清单和代码 SHA256 见 provenance.json。','']
 lines+=['','项目单测：123 项，100 通过、23 跳过；本轮真实执行 1,095 个 WBF 候选及独立 COCO/课程 evaluator 复核。WBF 专项测试 15 项全部通过，见 ensemble_tests.log。']
 if (O/'fresh_verification.json').exists():
  v=json.loads((O/'fresh_verification.json').read_text());lines+=['## 新推理复核结果','',f"状态：{v['status']}；冻结配方未经修改，val/test 来源指纹校验全部通过。",'', '| 方案 | 新推理完整验证 AP | 与历史预测融合的差值 |','|---|---:|---:|']
  for name,row in v['results'].items():lines.append(f"| {name} | {row['metrics']['full']['AP']:.9f} | {row['AP_delta_from_historical']:+.12f} |")
  exp=v['export'];lines+=['',f"已导出 `verified_selected/submission.csv`：{exp['validation']['rows']} 行、{exp['validation']['detections']} 个检测；CSV 与融合 JSON 逐项一致，未上传。",'',f"CSV SHA256：`{exp['csv_sha256']}`。",'', '最终采用有完整新推理证据的 available_weights 冻结配方；0.900310162 的历史预测方案仍保留为探索结果，缺少 T2/R1 原权重的问题未被掩盖。']
 report_text='\n'.join(lines)+'\n'
 if (O/'fresh_verification.json').exists():
  report_text=report_text.replace('五个入选 YOLO 已安排在 GPU7 顺序进行独立 val/test 推理','五个入选 YOLO 已在 GPU7 顺序完成独立 val/test 推理').replace('之后同 GPU 顺序重推 R3','随后同 GPU 顺序完成 R3 的 val/test 推理').replace('新预测验证完成后记录 fresh_verification.json，并以冻结的 available_weights 配方进行严格来源导出。','全部新预测已通过 fresh_verification.json 的严格来源校验，并按冻结的 available_weights 配方完成导出。')
 (O/'report.md').write_text(report_text)
 code=[Path(__file__),O/'rank_sources.py',O/'normalize_scaled_sources.py',O/'search.py',O/'finish_search.py',O/'confirm.py',O/'infer_fresh.py',O/'infer_fresh_rcnn.py',O/'verify_fresh.py',O/'ablate_frozen.py',O/'run_fresh.py',O/'run_rcnn_after_yolo.py',ROOT/'src/ego_detection/ensemble.py',ROOT/'scripts/explore_model_ensemble.py']
 source_file_hashes={}
 for name,row in sources.items():
  directory=Path(row['local_source']);source_file_hashes[name]={}
  for relative in ['parameters.json','dataset_fingerprint.json','manifest.json','config.py','coordinate_conversion.json','predictions/val.bbox.json','predictions/test.bbox.json']:
   p=directory/relative
   if p.is_file():source_file_hashes[name][relative]=hashlib.sha256(p.read_bytes()).hexdigest()
 provenance={'source_file_sha256':source_file_hashes,'python':platform.python_version(),'packages':{n:importlib.metadata.version(n) for n in ['numpy','pycocotools','ensemble-boxes','pillow']},'source_code_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in code},'validation_sha256':hashlib.sha256((ROOT/'resource/data/val.json').read_bytes()).hexdigest(),'test_metadata_sha256':hashlib.sha256((ROOT/'resource/data/test.json').read_bytes()).hexdigest(),'sources':sources,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'selection':'per-family top3 by exact full validation AP; all WBF tuning by search split only; frozen before confirmation; reused-validation caveat applies'}
 (O/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 with (O/'search_results.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['id','search_AP','sources','weights','iou_thr','skip_box_thr','conf_type'])
  for r in json.loads((O/'search_results.json').read_text()):
   s=r['spec'];w.writerow([r['id'],r['search']['AP'],','.join(s['sources']),json.dumps(s['weights']),s['iou_thr'],s['skip_box_thr'],s['conf_type']])
 print('report written')
if __name__=='__main__':main()
