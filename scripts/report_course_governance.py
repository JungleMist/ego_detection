#!/usr/bin/env python3
"""Publish a reviewed governance report without copying datasets into docs."""
from collections import Counter
import argparse
import csv
import json
from pathlib import Path
from PIL import Image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args(); out=args.analysis_dir; report=args.report
    audit=json.loads((out/'audit.json').read_text())
    review=json.loads((out/'review_manifest.json').read_text())
    remote=json.loads((out/'remote_execution.json').read_text())
    verification=json.loads((out/'verification.json').read_text())
    ledgers=[json.loads((out/name).read_text()) for name in
             ['train_ledger.json','val_single_ledger.json','val_ensemble_ledger.json']]
    datasets={mode:json.loads((out/f'datasets/{mode}/governance_record.json').read_text())
              for mode in ['baseline','labels','hard','random']}
    statuses={s:Counter(r['status'] for r in review['reviews'] if r['split']==s) for s in ['train','val']}
    report.parent.mkdir(parents=True,exist_ok=True)
    rows=review['reviews']
    examples=[]
    for status,category in [('verified_hard',3),('verified_hard',4),('verified_hard',1),
                            ('confirmed_issue',4),('needs_review',3),('needs_review',0)]:
        example=next((r for r in rows if r['split']=='train' and r['status']==status
                      and r['focus_category']==category and r not in examples),None)
        if example: examples.append(example)
    canvas=Image.new('RGB',(1600,320*((len(examples)+1)//2)), 'white')
    for index,row in enumerate(examples):
        with Image.open(row['evidence']) as picture:
            canvas.paste(picture.resize((800,320)),((index%2)*800,(index//2)*320))
    image=report.with_name(report.stem+'_examples.jpg');canvas.save(image,quality=94)
    with (out/'review_results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['review_id','split','image_id','group_id','focus_category',
                                               'status','reviewed','reason','evidence'])
        writer.writeheader()
        for row in rows: writer.writerow({key:row.get(key) for key in writer.fieldnames})
    lines=['# 课程标注与困难样本治理：首轮探索（2026-10-20）','',
        '**本轮已完成标注审计、指定课程模型的真实 GPU 推理、分组抽样目视复核，以及四套派生数据。未启动训练。**','',
        '原始课程验证/测试集保持不变；派生数据只使用原课程训练图。训练集预测是训练内诊断，不能作为泛化成绩。','',
        '## 1. 标注与来源核对','',
        '| 集合 | 图像 | 标注 | 未确认图像—类别组合 | 正负类别记录冲突 | 越界框 | 高重叠框对 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for split in ['train','val']:
        record=audit['splits'][split]; c=record['counts']
        lines.append(f"| {split} | {record['images']} | {record['annotations']} | {c['unknown_image_class_pairs']} / {record['image_class_pairs']} "
                     f"| {c.get('positive_negative_conflicts',0)} | {c.get('boundary_boxes',0)} | {c.get('high_overlap_pairs',0)} |")
    mapping='；'.join(f"{r['course_id']}={r['name']}→{r['original_id']}" for r in audit['category_mapping'])
    lines += ['',f"类别映射（课程ID=名称→原始ID）：{mapping}。",'',
              f"与原始 EgoObjects 元数据核对：{audit['raw_source_correspondence']['counts']}。"
              '核对字段包含图像尺寸、拍摄组、视频帧、负类别列表，以及标注图像ID、类别、bbox、area和实例ID；来源一致不代表语义标注无误。',
              'COCO/YOLO标签逐图对应检查未发现不一致。训练集既有退化框482256仍由基线清理机制剔除，不算本轮新增收益。',
              '训练集另有12个正面积框裁剪后为空，验证集有2个；既有YOLO转换会剔除这些框，也不计新增治理收益。'
              '例如复核图78/83对应104111/104181，不能把它们的未检出解释成模型能力不足。',
              '约74%的未知组合不能解释成漏标率。负类别冲突仅记录，不把全量EgoObjects的监督方案直接套到课程训练。',
              f"train/val无共同图像ID，但共享{audit['split_overlap']['capture_groups']}个拍摄组和"
              f"{audit['split_overlap']['instances']}个实例ID；后续结果仍需注意课程划分的组内评估特点。",'',
              '## 2. 指定权重与真实推理','',
              '- 源课程实验：`202610131448`；模型为YOLO26x-P2，未使用全量数据模型。',
              f"- 权重SHA-256：`{remote['checkpoint_sha256']}`。",
              f"- 验证重跑AP={remote['validation_AP']:.7f}，与历史课程AP约0.879一致。",
              '- 使用`imgsz=960,batch=4,conf=0.001,max_det=100`；类别顺序和步长[4,8,16,32]检查通过。',
              f"- 物理GPU={remote['physical_gpu']}，未中断已有任务；10,000张训练图全部返回结果。",
              '- 独立目录保存日志、预测、配置和指纹；源run的manifest/parameters及源元数据未改变。','',
              '| 预测 | AP | AP75 | 高分背景或漏标候选 | 定位低于0.90候选 | 漏检或低置信候选 |',
              '|---|---:|---:|---:|---:|---:|']
    for row in ledgers:
        e=row['event_counts'];m=row['metrics']
        lines.append(f"| {row['source']} / {row['split']} | {m['AP']:.6f} | {m['AP75']:.6f} "
                     f"| {e.get('background_or_unannotated',0)} | {e.get('localization_below_090',0)} | {e.get('miss_or_low_confidence',0)} |")
    lines += ['', '以上候选使用COCO一对一匹配，并辅以score≥0.5的未匹配预测、score<0.25的低分检出和IoU=0.90定位检查。'
              '候选数量不是正式AP误差贡献，也不是已确认错标数；不同事件可能来自同一图。','',
              '## 3. 目视复核与保守决策','',
              '| 集合 | 已复核 | 正常困难样本 | 需进一步确认 | 确认问题 |','|---|---:|---:|---:|---:|']
    for split in ['train','val']:
        c=statuses[split]
        lines.append(f"| {split} | {sum(r.get('reviewed',False) for r in rows if r['split']==split)} "
                     f"| {c['verified_hard']} | {c['needs_review']} | {c['confirmed_issue']} |")
    focus=sum(r['focus_category'] in [1,3,4] for r in rows)
    lines += ['',f"共{len(rows)}张正式复核图，其中{focus}张聚焦box/bottle/chair；全队列每个拍摄组最多两张。"
              '图例包含全图、GT、预测和局部放大，每条决策保留独立证据及理由。',
              '可确认的困难因素包括遮挡、截断、低对比、细小目标及容器形状变化。'
              '高重叠框往往带不同实例ID，存在遮挡/跟踪歧义；未知类别预测也不能直接作为干净背景。',
              '复核范围说明：正式台账为训练140/验证60；结构审计预览另有3张训练图未进入正式队列，'
              '因此实际查看了203张不同图，较计划上限多3张。这3张未进入修正集或困难采样集，完整预览另存structural_review/。',
              f"本轮实际应用的新增训练标注修正为{len(datasets['labels']['applied_corrections'])}条。"
              '未确认项保持原样，未因模型一致或框重叠而自动补标/删标。',
              f'![代表性训练集复核图]({image.name})','']
    for row in examples:
        lines.append(f"- `{row['review_id']}` / {row['status']}: {row['reason']}")
    lines += ['', '确认新增的两条chair标注如下，原始标注ID均为空（add）；来源图像保留不变，未编造实例ID。'
              '矩形范围在局部图中目视检查后取整，仍属于首轮人工复核标签，建议正式训练前再由第二位复核者确认。',
              '', '| 原训练图像ID | 新标注ID | bbox [x,y,w,h] |', '|---|---:|---|']
    for correction in datasets['labels']['applied_corrections']:
        lines.append(f"| {correction['image_id']} | {correction['resolved_annotation_id']} | {correction['after']['bbox']} |")
    lines += ['', '## 4. 派生数据与独立对照','', '| 版本 | 训练图数 | 新增修正 | 额外重复图 | val/test字节保留 |',
              '|---|---:|---:|---:|---|']
    for mode,row in datasets.items():
        lines.append(f"| {mode} | {row['train_images']} | {len(row['applied_corrections'])} | {len(row['lineage'])} "
                     f"| {row['val_test_bytes_preserved']} |")
    lines += ['', 'baseline/labels只比较标签修正；hard/random保持原训练标签，按相同拍摄组和focus类别配对、同数量重复。'
              '每张最多额外重复一次，最多增加10%，派生图像/标注使用唯一整数ID并保留来源映射。'
              '配对的是focus类别，不能假定其余共现类别的框数也完全相同。',
              '本轮只增加43张（0.43%），不为凑满10%而纳入待定样本。hard/random的训练图数相同、更新步数相同；'
              '它们的共现目标数量略有差别，清理后分别为42,665/42,686框，应作为对照局限记录。'
              'baseline/labels清理后分别为42,480/42,482框。',
              '困难采样的收益必须通过hard/random受控训练验证，'
              '不能仅根据候选检出数或训练集AP判断。', '',
              f"完整单测：{verification['tests']['total']}项，{verification['tests']['passed']}项通过、"
              f"{verification['tests']['skipped']}项因可选依赖或平台条件跳过。四套数据均通过现有prepare_yolo_data入口，"
              '源COCO/YAML及源YOLO标签指纹不变；派生训练图与重复来源均无val/test ID，所有派生ID保持整数且唯一。', '',
              '## 5. 复现命令与产物','',
              '以下命令在同步本轮代码后的仓库根目录执行。Linux推理沿用项目环境；macOS离线台账需要pycocotools和numpy。'
              '数据文件和完整证据不提交Git；Linux派生数据已另行构建并校验，不能直接拷贝含macOS绝对路径的软链接目录。',
              '远程实际执行使用outputs内的隔离源码快照；推理快照和最终源码的指纹均已记录，后续增强的父进程检查另有单测覆盖。'
              '复核图保存在本地，清单中的原始证据路径保留；向服务器镜像复核图的动作被自动审批拒绝，未执行。',
              '```bash',
              'OUT=outputs/analysis/20261020_annotation_governance',
              'RUN=outputs/20261013/yolo26x_80e_960p_p2_scale_mosaic/202610131448',
              'CUDA_VISIBLE_DEVICES=1 uv run --no-sync python -m ego_detection infer-yolo26 --run-dir "$RUN" --split val --out-dir "$OUT/infer_val_rerun" --predict.imgsz=960 --predict.batch=4 --predict.conf=0.001 --predict.max_det=100',
              'CUDA_VISIBLE_DEVICES=1 uv run --no-sync python -m ego_detection infer-yolo26 --run-dir "$RUN" --split train --out-dir "$OUT/infer_train_rerun" --predict.imgsz=960 --predict.batch=4 --predict.conf=0.001 --predict.max_det=100',
              'PYTHONPATH=src uv run --no-sync python scripts/govern_course_annotations.py audit --out-dir "$OUT" --raw-train /path/to/EgoObjectsV1_unified_train.json',
              'PYTHONPATH=src uv run --no-sync python scripts/govern_course_annotations.py ledger --split train --predictions "$OUT/infer_train_rerun/predictions/train.bbox.json" --name course_B_train --output "$OUT/train_ledger.json"',
              'PYTHONPATH=src uv run --no-sync python scripts/govern_course_annotations.py ledger --split val --predictions "$OUT/infer_val_rerun/predictions/val.bbox.json" --name single_B --output "$OUT/val_single_ledger.json"',
              'ENSEMBLE=outputs/analysis/20261019_model_ensemble_v2/selected/val.bbox.json',
              'PYTHONPATH=src uv run --no-sync python scripts/govern_course_annotations.py ledger --split val --predictions "$ENSEMBLE" --name ensemble_ABCDE --output "$OUT/val_ensemble_ledger.json"',
              'PYTHONPATH=src uv run --no-sync python scripts/govern_course_annotations.py review --out-dir "$OUT" --audit "$OUT/audit.json" --ledgers "$OUT/train_ledger.json" "$OUT/val_single_ledger.json" "$OUT/val_ensemble_ledger.json" --train-predictions "$OUT/infer_train_rerun/predictions/train.bbox.json" --val-predictions "$ENSEMBLE"',
              '# Review the gallery and record decisions in review_manifest.json before building.',
              'for MODE in baseline labels hard random; do',
              '  PYTHONPATH=src uv run --no-sync python scripts/govern_course_annotations.py build --review-manifest "$OUT/review_manifest.json" --mode "$MODE" --out-dir "$OUT/datasets/${MODE}_rerun"',
              'done',
              '```', '',
              'GPU编号1指物理GPU，重跑前根据空闲情况选择。独立推理/派生目录必须不存在；缺少指定best.pt时直接报错。'
              '复核页面可用review子命令重新生成，逐条编辑review_manifest.json的状态、理由及corrections后再build；'
              '新生成页面默认pending，不能自动批准修正。', '',
              '训练命令仅供下一阶段使用，**本轮未执行**；8卡×每卡4张与原课程run的global batch=32一致。'
              '所有对照使用相同GPU数、batch、seed及训练日程：',
              '```bash',
              'uv run --locked --no-sync python -m ego_detection run-yolo26 --config configs/experiments/data_enhance/governance_baseline.yaml --data-root "$OUT/datasets/baseline_rerun" --gpus 8',
              'uv run --locked --no-sync python -m ego_detection run-yolo26 --config configs/experiments/data_enhance/governance_labels.yaml --data-root "$OUT/datasets/labels_rerun" --gpus 8',
              'uv run --locked --no-sync python -m ego_detection run-yolo26 --config configs/experiments/data_enhance/governance_hard.yaml --data-root "$OUT/datasets/hard_rerun" --gpus 8',
              'uv run --locked --no-sync python -m ego_detection run-yolo26 --config configs/experiments/data_enhance/governance_random.yaml --data-root "$OUT/datasets/random_rerun" --gpus 8',
              '```','',
              '完整证据位于`outputs/analysis/20261020_annotation_governance/`：`audit.json`、三个`*_ledger.json`、'
              '`positive_negative_conflicts.json`、`unknown_image_class_pairs.csv`、'
              '`review_manifest.json`、`review_results.csv`、`review/index.html`、`datasets/*/governance_record.json`及远程推理记录。',
              '验证结果、源码指纹与源文件保持性检查另见该目录的`verification.json`和`unit_tests.txt`。',
              '尚未执行任何新训练，因此不宣称修正标注或困难采样已经提高课程验证AP。','']
    report.write_text('\n'.join(lines))
    print(report)


if __name__=='__main__':main()
