from pathlib import Path
from collections import Counter
import csv, hashlib, json
from ego_detection.submission import validate_submission
from ego_detection.predictions import validate_predictions
root=Path(__file__).resolve().parents[3]
out=Path(__file__).resolve().parent
fresh=out/'results'
old=root/'outputs/analysis/20261022_yolo26x_yolo26l_wbf/results'
summary=json.loads((fresh/'summary.json').read_text())
previous=json.loads((old/'summary.json').read_text())
assert json.loads((fresh/'status.json').read_text())['status']=='completed'
assert summary['exported']['inference_verified'] is True
assert json.loads((fresh/'provenance.json').read_text())['allow_unverified_sources'] is False
selected=fresh/'selected'
meta=root/'resource/data/test.json'
csvfile=selected/'submission.csv'; predfile=selected/'test.bbox.json'
csvcheck=validate_submission(meta,csvfile); jsoncheck=validate_predictions(meta,predfile)
assert csvcheck['ok'] and jsoncheck['ok']
with csvfile.open(newline='') as f:
    reader=csv.DictReader(f); rows=list(reader)
flattened=[d for row in rows for d in json.loads(row['predictions'])]
canon=lambda items:Counter(json.dumps(x,sort_keys=True,separators=(',',':')) for x in items)
assert canon(flattened)==canon(json.loads(predfile.read_text()))
assert len(rows)==2000 and len({r['id'] for r in rows})==2000
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
audit=json.loads((out/'fresh_inference_audit.json').read_text())
record={'status':'passed','csv_validation':csvcheck,'json_validation':jsoncheck,'csv_json_predictions_exact_match':True,'source_inference_verified':True,'recipe':summary['exported']['spec'],'previous_recipe':previous['exported']['spec'],'same_recipe':summary['exported']['spec']==previous['exported']['spec'],'previous_full_ap':previous['proposed']['full']['AP'],'fresh_full_ap':summary['proposed']['full']['AP'],'full_ap_delta':summary['proposed']['full']['AP']-previous['proposed']['full']['AP'],'source_prediction_equality':{model:{split:a['fresh_prediction_sha256'][split]==a['historical_prediction_sha256'][split] for split in ['val','test']} for model,a in audit.items()},'test_json_sha256':sha(predfile),'submission_sha256':sha(csvfile),'submission_matches_previous':sha(csvfile)==sha(old/'selected/submission.csv'),'predictions_match_previous':sha(predfile)==sha(old/'selected/test.bbox.json')}
(out/'verification.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
