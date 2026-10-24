import hashlib
import json
from pathlib import Path
O=Path('/home/sujunhang/ego_detection/outputs/analysis/20261023_expanded_wbf')
p=json.loads((O/'provenance.json').read_text())
s=json.loads((O/'search_sources.json').read_text())
p['search_prediction_sha256']={name:row['prediction_sha256']['val'] for name,row in s.items()}
p['search_sources_sha256']=hashlib.sha256((O/'search_sources.json').read_bytes()).hexdigest()
p['validation_input_comparison_sha256']=hashlib.sha256((O/'validation_input_comparison.json').read_bytes()).hexdigest()
p['historical_preliminary_excluded_from_final_search_count']=True
p['legacy_exploratory_sources_not_selected']=['T1','T3','R2']
(O/'provenance.json').write_text(json.dumps(p,indent=2)+'\n')
report=O/'report.md'
report.write_text(report.read_text()+'\n补充：旧预测预搜索在冻结前终止并归档，757 个最终候选使用 search_sources.json 记录的输入；恢复的 T2/R1 与六个 m/s 均使用本轮新验证预测。T1/T3/R2 历史预测仅用于候选探索，未进入最终11个来源，最终配方已完成全部 val/test 严格来源校验。\n')
print(json.dumps({'final_status':json.loads((O/'final_status.json').read_text()),'selected_sources_verified':len(json.loads((O/'inference_audit.json').read_text())),'server_report':str(report)}))
