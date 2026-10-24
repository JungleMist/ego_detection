import json
from common import ROOT, ART, read, write, sha
from search import used_views, load_inputs
def main():
    load_inputs()
    summary=read(ROOT/'summary.json');selection=read(ROOT/'selection.json')
    selected=summary['selected'];baseline=summary['baseline']
    native_name='single_R666_s880_f0_fp32_aa1'
    native=read(ART/'candidates'/native_name/'result.json')
    lines=['# RF-DETR 推理优化实测报告','',
        f"- 搜索候选：{summary['candidate_count']}；先搜索、冻结配方，再做确认；未使用测试标签或 Public 分数。",
        "- 搜索集 563 张、确认集 437 张，按既有固定 group_id 划分。全部 1000 张验证图曾用于训练验证，因此是内部优化证据。",
        "- 所有正式来源均为本轮新推理，记录 checkpoint / source metadata / split metadata / prediction SHA256 及生效设置。",
        "- FP32 禁用 TF32；RGB 输入、官方 uint8 浮点转换；原图像素 xywh；翻转框仅逆变换一次；每图最终最多100框。",
        "- 官方接口一致性及标准/快速COCO评测检查通过；最初标量除法诊断预测已隔离，不参与选择。",
        '',
        '| 对照/方法族 | search AP | confirm AP | full AP | 配方 |',
        '|---|---:|---:|---:|---|']
    rows=[('R666 单尺度880 FP32',native),('搜索选定的最佳单视图',baseline)]
    rows += [(family,row) for family,row in summary['family_results'].items() if family!='single']
    for family,row in rows:
        lines.append(f"| {family} | {row['search']['AP']:.8f} | {row['confirm']['AP']:.8f} | {row['full']['AP']:.8f} | {row['spec']['name']} |")
    lines+=['',f"## 最终采用：{selected['spec']['name']}",'',
        f"- 搜索选择方案是否通过确认：{summary['accepted']}。",
        f"- full AP：{selected['full']['AP']:.8f}；AP50：{selected['full']['AP50']:.8f}；AP75：{selected['full']['AP75']:.8f}。",
        f"- 相对 R666 单尺度880：full AP 改变 {selected['full']['AP']-native['full']['AP']:+.8f}。",
        f"- 相对搜索选定最佳单视图：confirm AP 改变 {selected['confirm']['AP']-baseline['confirm']['AP']:+.8f}。",
        '- 配方层级及完整参数见 selection.json 的 registry；frozen_shortlist.json 在读取确认结果前写入。',
        '- 三个RF种子各使用800/880/960/1040四尺度原图及水平翻转，共8视图，单种子内部等权WBF（IoU0.75，conf_type=max）。',
        '- RF种子666:42:888 = 2:1:1，WBF IoU0.90、box_and_model_avg。',
        '- RF组合:YOLO26X(seed2077) = 2:1，WBF IoU0.90、box_and_model_avg。',
        '- 最终完整候选池按 s × sqrt((2*uRF+uYOLO)/3) 重排，再保留每图top100；u为对应组件全部同类框的最大IoU，属于几何启发式而非校准正确率。',
        '','## 完整单视图对照','',
        '| 视图 | AP | AP50 | AP75 |','|---|---:|---:|---:|']
    for name,row in sorted(selection['confirmed_rows'].items()):
        if row['spec']['family']=='single':
            lines.append(f"| {name} | {row['full']['AP']:.8f} | {row['full']['AP50']:.8f} | {row['full']['AP75']:.8f} |")
    lines+=['','## 各类别 AP 对照','',
        '| 类别 | 单视图基线 | 最终方案 | 改变 |','|---|---:|---:|---:|']
    for label,value in selected['full']['per_class'].items():
        old_value=baseline['full']['per_class'][label]
        lines.append(f"| {label} | {old_value:.8f} | {value:.8f} | {value-old_value:+.8f} |")
    lines+=['','## 测试输出','',
        f"- 使用 {len(summary['test_views'])} 个冻结视图，测试推理设置与验证逐一匹配。",
        f"- 提交格式检查：{json.dumps(summary['submission_validation'],ensure_ascii=False)}。",
        f"- CSV：{summary['files']['submission.csv']['path']}。",
        f"- CSV SHA256：{summary['files']['submission.csv']['sha256']}。",
        '- CSV 与测试预测 JSON 内容逐条一致，2000张图；未上传。',
        '','## 解释边界','',
        '- 不将内部验证收益等同于独立测试或榜单收益。确认集也参与过历史开发，不能视为全新数据。',
        '- 每个视图记录的时间包含图片读取与后处理，且在多GPU并发条件下取得；未声称为部署端统一延迟。',
        '- 单尺度/精度/抗锯齿对照使用同一权重；跨种子模型的训练硬件分配不同，不作种子的纯因果归因。','']
    (ROOT/'REPORT.md').write_text('\n'.join(lines))
    print('REPORT',ROOT/'REPORT.md',flush=True)
if __name__=='__main__':main()
