from pathlib import Path
import csv,json,statistics,sys
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import explore_model_ensemble as engine
import numpy as np


def label(name):
    return ('DETR' if name.startswith('D') else 'Faster R-CNN')+' R'+('101' if '101' in name else '50')+' '+('AdamW' if name.endswith('A') else 'MuSGD')


def main():
    result=OUT/'results';summary=json.loads((result/'summary.json').read_text());config=json.loads((OUT/'experiment_config.json').read_text())
    engine.initialize(config,str(result));singles={r['spec']['sources'][0]:r for r in summary['singles']}
    clipped={};ids=[x['id'] for x in engine.STATE['data']['images']]
    for name in singles:
        path=result/'clipping_controls'/name;path.mkdir(parents=True,exist_ok=True)
        predictions=engine.fuse_predictions(engine.STATE['data']['images'],[engine.STATE['predictions'][name]],weights=[1],method='nms',iou_thr=1.0,skip_box_thr=.001,max_det=100)
        engine.write_json(path/'val.bbox.json',predictions)
        clipped[name]=engine.evaluate(predictions,ids,path/'full_metrics.json')
        print('CLIP_CONTROL',name,singles[name]['full']['AP'],clipped[name]['AP'],flush=True)
    engine.write_json(result/'clipping_controls.json',clipped)
    rows=[]
    for row in summary['shortlist']:
        d,f=row['spec']['sources'];baseline=max([singles[d],singles[f]],key=lambda x:x['search']['AP'])
        rows.append(dict(DETR=d,FasterRCNN=f,recipe=row['spec']['name'],weights=row['spec']['weights'],iou=row['spec']['iou_thr'],confidence=row['spec']['conf_type'],search_AP=row['search']['AP'],confirm_AP=row['confirm']['AP'],full_AP=row['full']['AP'],AP50=row['full']['AP50'],AP75=row['full']['AP75'],AP_small=row['full']['AP_small'],AP_medium=row['full']['AP_medium'],AP_large=row['full']['AP_large'],full_gain_vs_best_member=row['full']['AP']-max(singles[d]['full']['AP'],singles[f]['full']['AP']),full_gain_vs_best_clipped_member=row['full']['AP']-max(clipped[d]['AP'],clipped[f]['AP']),confirm_gain=row['confirm']['AP']-baseline['confirm']['AP'],passes_pair_confirmation=row['search']['AP']>baseline['search']['AP'] and row['confirm']['AP']>baseline['confirm']['AP']))
    with (OUT/'pair_summary.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    engine.write_json(OUT/'pair_summary.json',rows)
    best=summary['proposed'];baseline=summary['baseline'];full_best=max(summary['singles'],key=lambda r:r['full']['AP']);spec=best['spec'];d,f=spec['sources']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ds=['D50A','D50M','D101A','D101M'];fs=['F50A','F50M','F101A','F101M'];matrix=np.zeros((4,4));gains=np.zeros((4,4))
    for row in rows:
        i=ds.index(row['DETR']);j=fs.index(row['FasterRCNN']);matrix[i,j]=row['full_AP'];gains[i,j]=100*row['full_gain_vs_best_member']
    fig,ax=plt.subplots(figsize=(8.3,6.4),constrained_layout=True);im=ax.imshow(matrix,cmap='Blues',vmin=min(matrix.min(),.75),vmax=matrix.max()+.003)
    for i in range(4):
        for j in range(4):ax.text(j,i,f'{matrix[i,j]:.4f}\n({gains[i,j]:+.2f} pp)',ha='center',va='center',color='white' if matrix[i,j]>(matrix.max()+matrix.min())/2 else '#172a3c',fontsize=11)
    ax.set_xticks(range(4),['R50\nAdamW','R50\nMuSGD','R101\nAdamW','R101\nMuSGD']);ax.set_yticks(range(4),['R50 AdamW','R50 MuSGD','R101 AdamW','R101 MuSGD'])
    ax.set_xlabel('Faster R-CNN');ax.set_ylabel('Deformable DETR');ax.set_title('Local WBF: full-validation AP\nParameters selected on search groups; gain vs best pair member',fontsize=12)
    fig.colorbar(im,ax=ax,label='COCO AP@0.50:0.95',shrink=.85);fig.savefig(OUT/'pair_comparison.png',dpi=170);fig.savefig(OUT/'pair_comparison.svg');plt.close(fig)
    text=['# 本地 DETR / Faster R-CNN WBF 融合验证','',f'搜索区选定的全局候选：{label(d)} + {label(f)}。全验证AP={best["full"]["AP"]:.6f}；搜索区选定单模型基线AP={baseline["full"]["AP"]:.6f}；增益={100*(best["full"]["AP"]-baseline["full"]["AP"]):+.2f}个百分点。搜索和确认区均超过基线：{summary["accepted"]}。','',
      '## 范围与方法','',
      '本轮在本地macOS CPU对服务器已完成的单模型验证预测做离线框级融合及COCO评分，没有重新执行单模型CUDA前向、Mac模型推理或训练。八份导入预测SHA-256与服务器一致，标注指纹及各源val/test checkpoint归属一致。只使用最近八组固定80轮、960×960、有效batch64实验，不含更早20/50轮模型或YOLO。','',
      '按group_id划分：搜索147组/563图，确认98组/437图，组间不交叉。每配对比较权重1:1/2:1/1:2、IoU0.55/0.70/0.85、box_and_model_avg/max两种置信度，共288个WBF候选和8个单模型。skip_box_thr=0.001、max_det=100固定。每配对和全局参数只由搜索区选择，确认前冻结，未按确认/全验证结果改参。单模型及16个冻结方案另用resource/eval.py核验。','',
      '注意：源checkpoint已经使用整套验证集选模，因此这里的确认区仅是融合参数的内部确认，不是新外部测试集；全验证AP不是竞赛测试分数。','',
      '## 全局候选配方','',f'模型：{label(d)} + {label(f)}；权重D:F={spec["weights"]}；IoU={spec["iou_thr"]}；置信度={spec["conf_type"]}。',
      f'搜索AP：{baseline["search"]["AP"]:.6f} → {best["search"]["AP"]:.6f}；确认AP：{baseline["confirm"]["AP"]:.6f} → {best["confirm"]["AP"]:.6f}。',
      f'按全验证AP更强的单模型是{label(full_best["spec"]["sources"][0])}，AP={full_best["full"]["AP"]:.6f}。融合相对它增益{100*(best["full"]["AP"]-full_best["full"]["AP"]):+.2f}个百分点。',
      f'纯WBF后处理三次串行秒数={summary["fusion_only_benchmark_seconds"]}，中位{statistics.median(summary["fusion_only_benchmark_seconds"]):.3f}秒/1000图；不含GPU原模型推理或JSON读取，不能作为端到端时延。','',
      '| 指标 | 搜索选定单模型基线 | WBF | 差值，百分点 |','|---|---:|---:|---:|']
    for key in engine.METRICS[:6]:text.append(f'| {key} | {baseline["full"][key]:.6f} | {best["full"][key]:.6f} | {100*(best["full"][key]-baseline["full"][key]):+.2f} |')
    text+=['','## 16种配对','', '每行参数均按搜索区预选；ΔAP对比配对成员中全验证更强者，内部确认对比配对内按搜索区选定的单模型。', '', '| 配对 | 权重D:F | IoU / 置信度 | 搜索AP | 确认AP | 全验证AP | ΔAP，百分点 | 内部确认 |','|---|---|---|---:|---:|---:|---:|---|']
    for r in sorted(rows,key=lambda r:-r['search_AP']):text.append(f'| {label(r["DETR"])} + {label(r["FasterRCNN"])} | {r["weights"]} | {r["iou"]} / {r["confidence"]} | {r["search_AP"]:.6f} | {r["confirm_AP"]:.6f} | {r["full_AP"]:.6f} | {100*r["full_gain_vs_best_member"]:+.2f} | {r["passes_pair_confirmation"]} |')
    text+=['','![16种配对](pair_comparison.png)','','## 单模型及裁边控制','', '控制仅做与融合一致的原图裁边、低分过滤和数量上限，不合并框或改变分数；未利用它重新调参。pair_summary.csv同时记录相对最佳裁边成员的增益。','', '| 单模型 | 搜索AP | 确认AP | 全验证AP | 仅裁边/过滤AP |','|---|---:|---:|---:|---:|']
    for name,row in singles.items():text.append(f'| {label(name)} | {row["search"]["AP"]:.6f} | {row["confirm"]["AP"]:.6f} | {row["full"]["AP"]:.6f} | {clipped[name]["AP"]:.6f} |')
    text+=['','## 逐类别AP','', '| 类别 | 基线 | WBF | 差值，百分点 |','|---|---:|---:|---:|']
    for name,value in baseline['full']['per_class'].items():text.append(f'| {name} | {value:.6f} | {best["full"]["per_class"][name]:.6f} | {100*(best["full"]["per_class"][name]-value):+.2f} |')
    text+=['','## 边界与产物','',
      '小目标GT仅51个。源Faster R-CNN已做score_thr0.05和NMS，DETR保留每图100候选；离线WBF不能恢复源推理已过滤的框。没有重新校准分数、TTA或外部独立测试。','',
      'results/selected/val.bbox.json和val_metrics.json是按内部确认规则接受的方案；若融合未通过则回退单模型。全部原始候选仍保留在results/candidates。本轮未生成测试提交或上传。','',
      '配置experiment_config.json；来源source_inference_audit.json、import_provenance.json、results/provenance.json；全部296项搜索results/search_results.csv；冻结results/frozen_shortlist.json；16配对pair_summary.csv；纯裁边控制results/clipping_controls.json。','',
      '运行脚本run_local_validation.py使用同目录.venv，当前results已存在时会拒绝覆盖，复现需使用新输出目录。项目依赖、锁文件、源标注和原单模型预测均未修改。']
    (OUT/'report.md').write_text('\n'.join(text)+'\n')
    print('FINAL',json.dumps(dict(best=spec,accepted=summary['accepted'],baseline=baseline['spec'],baseline_full=baseline['full'],best_full=best['full'],best_single_full=full_best['full'],pair_confirmation_count=sum(r['passes_pair_confirmation'] for r in rows))),flush=True)

if __name__=='__main__':main()
