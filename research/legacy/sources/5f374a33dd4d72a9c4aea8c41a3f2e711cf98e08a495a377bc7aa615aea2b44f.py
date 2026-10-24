from pathlib import Path
import hashlib,json,shutil
p=Path(__file__).resolve().parent
s=json.loads((p/'results/summary.json').read_text())
v=json.loads((p/'verification.json').read_text())
a=json.loads((p/'fresh_inference_audit.json').read_text())
assert v['status']=='passed' and s['exported']['inference_verified']
final=p/'submission.csv'
assert not final.exists()
shutil.copyfile(p/'results/selected/submission.csv',final)
assert hashlib.sha256(final.read_bytes()).hexdigest()==v['submission_sha256']
spec=s['exported']['spec']
lines=['# YOLO26X + YOLO26L WBF 更新后重跑','',
'使用代码提交 `c65d6eb0`。模型固定为上轮选定的 YOLO26X mosaic_05 和 YOLO26L MuSGD best.pt；没有重新训练或更换模型。',
'', '## 执行结果', '',
'- 服务器独立输出目录重新完成两个模型各 1,000 张验证图、2,000 张测试图的真实 CUDA 推理，共 6,000 次图像推理。',
'- 推理保持 imgsz=960、batch=4、conf=0.001、max_det=100；物理 GPU 7，进程 PyTorch 显存上限 12%。原实验及在训任务未被停止或改写。',
'- 本地使用更新后的代码执行 20 个候选：2 个单模型和 18 个 WBF。固定 seed=3407、搜索比例 60%、按 group_id 分割；搜索 563 图、复核 437 图。',
'- 参数仅由搜索区选定并冻结，复核区作是否接受的检查；最终融合通过检查。',
'- 新预测的权重、元数据、预测文件 SHA256 和 val/test 推理参数通过严格校验，未启用历史兼容选项。',
'- WBF 相关测试 15/15 通过；非空入围结果另用原始 resource/eval.py 复核。',
'', '| 模型 | 全验证集 mAP50-95 | AP50 | AP75 |','|---|---:|---:|---:|']
for row in s['singles']+[s['proposed']]:
 m=row['full']; lines.append(f"| {row['spec']['name']} | {m['AP']:.6f} | {m['AP50']:.6f} | {m['AP75']:.6f} |")
lines += ['',f"最终配方：X:L={spec['weights']}，IoU={spec['iou_thr']}，conf_type={spec['conf_type']}，skip_box_thr={spec['skip_box_thr']}，max_det={spec['max_det']}。",'',
f"相对 YOLO26X 单模型，mAP 提高 {(s['proposed']['full']['AP']-s['baseline']['full']['AP'])*100:.4f} 个百分点。",'',
'## 与上一轮比较','',
f"旧预测固定输入的代码重放：配方、全部指标、测试 JSON 和 CSV 均与上一轮完全一致。该重放使用历史兼容模式，仅作为代码变化对照。", 
f"本轮真实重新推理：各来源 val/test 预测与旧文件的字节指纹一致情况为 `{v['source_prediction_equality']}`。最终 CSV 与上一轮字节一致：{v['submission_matches_previous']}。",'',
'## 最终提交文件','',
f"`submission.csv`：{v['csv_validation']['rows']} 行、{v['csv_validation']['detections']} 个检测框；图片顺序/ID、类别、坐标、分数及每图检测上限通过校验；CSV 与融合 JSON 逐项完全一致。",'',
f"SHA256：`{v['submission_sha256']}`。",'',
'验证集 mAP 不是竞赛测试集分数。源 checkpoint 已用课程验证集选模，内部复核不构成全新独立测试。本轮未上传提交。','',
'可追溯产物：`verification.json`、`fresh_inference_audit.json`、`execution_record.json`、`remote/inference/`、`results/provenance.json`、`results/selected/test_sources.json`、`results/search_results.csv`。','']
(p/'report.md').write_text('\n'.join(lines))
print(final)
