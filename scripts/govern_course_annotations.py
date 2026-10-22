#!/usr/bin/env python3
"""Audit, triage, visually review, and derive course-only training datasets.

Run from the repository root with PYTHONPATH=src; use --help for each stage.
No subcommand trains a model or modifies resource/data.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import html
import json
from pathlib import Path

from ego_detection.annotation_governance import (
    audit_annotations, build_derived_dataset, error_candidates, select_review_images, write_json)
from ego_detection.data import dataset_fingerprint, load_coco


def font(size):
    from PIL import ImageFont
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_review(data_root, output, reviews, prediction_files):
    from PIL import Image, ImageDraw, ImageOps

    documents = {s: load_coco(data_root / f"{s}.json") for s in ("train", "val")}
    image_by_id = {s: {i["id"]: i for i in d["images"]} for s,d in documents.items()}
    annotations = {s: defaultdict(list) for s in documents}
    categories = {c["id"]: c["name"] for c in documents["train"]["categories"]}
    for split, data in documents.items():
        for annotation in data["annotations"]:
            annotations[split][annotation["image_id"]].append(annotation)
    predictions = {s: defaultdict(list) for s in documents}
    for split, path in prediction_files.items():
        for prediction in json.loads(path.read_text()):
            if prediction["score"] >= .25:
                predictions[split][prediction["image_id"]].append(prediction)
    gallery = output / "review"
    (gallery / "images").mkdir(parents=True, exist_ok=True)
    (gallery / "sheets").mkdir(exist_ok=True)
    tiles, entries = [], []
    for number, review in enumerate(reviews, 1):
        split, image_id = review["split"], review["image_id"]
        info = image_by_id[split][image_id]
        original = Image.open(data_root / "images" / info["file_name"]).convert("RGB")
        lead = review["lead"]
        bbox = lead.get("bbox")
        if bbox is None:
            bbox = next((a["bbox"] for a in annotations[split][image_id]
                         if a["category_id"] == review["focus_category"]), [0,0,info["width"],info["height"]])
        x,y,w,h = bbox
        cx,cy = x+w/2,y+h/2
        cw,ch = max(w*1.8,120),max(h*1.8,120)
        crop = (max(0,int(cx-cw/2)),max(0,int(cy-ch/2)),min(info['width'],int(cx+cw/2)),min(info['height'],int(cy+ch/2)))
        if crop[2] <= crop[0] or crop[3] <= crop[1]:
            crop = (0,0,info['width'],info['height'])
        canvas = Image.new("RGB", (1600,640), "#f4f6f7")
        draw = ImageDraw.Draw(canvas)
        draw.text((12,8), f"#{number:03d} {split} {image_id} | {categories[review['focus_category']]} | {lead['type']}",
                  fill="black",font=font(22))
        draw.text((12,40), "GREEN = GT   CYAN = prediction score >= .25   MAGENTA = review focus   |   original / zoom",
                  fill="#263238",font=font(17))
        for panel, region in enumerate(((0,0,info['width'],info['height']), crop)):
            picture = original.crop(region)
            picture.thumbnail((780,540))
            left = panel*800+(800-picture.width)//2
            top = 75+(540-picture.height)//2
            canvas.paste(picture,(left,top))
            sx,sy = picture.width/(region[2]-region[0]),picture.height/(region[3]-region[1])
            def rectangle(box, color, title, thickness=2):
                xx,yy,ww,hh=box
                x1,x2=max(xx,region[0]),min(xx+ww,region[2]); y1,y2=max(yy,region[1]),min(yy+hh,region[3])
                if x2<=x1 or y2<=y1: return
                coordinates=(left+(x1-region[0])*sx,top+(y1-region[1])*sy,left+(x2-region[0])*sx,top+(y2-region[1])*sy)
                draw.rectangle(coordinates,outline=color,width=thickness)
                draw.text((coordinates[0]+2,coordinates[1]+1),title,fill=color,font=font(14),stroke_width=1,stroke_fill="black")
            for a in annotations[split][image_id]:
                rectangle(a['bbox'],"#7eff71",f"GT {categories[a['category_id']]} {a['id']}")
            for p in sorted(predictions[split][image_id],key=lambda p:-p['score'])[:12]:
                rectangle(p['bbox'],"#00e5ff",f"{categories[p['category_id']]} {p['score']:.2f}")
            rectangle(bbox,"#ff4de3","focus",3)
        destination = gallery / "images" / f'{number:03d}_{review["review_id"]}.jpg'
        canvas.save(destination, quality=90)
        review["evidence"] = str(destination.resolve())
        review["number"] = number
        thumbnail = canvas.resize((800,320))
        tiles.append(thumbnail)
        entries.append(f'<article id="case-{number}"><h3>#{number} {html.escape(review["review_id"])} '
                       f'{html.escape(lead["type"])}</h3><a href="images/{destination.name}">'
                       f'<img src="images/{destination.name}" width="100%"></a></article>')
    for offset in range(0,len(tiles),6):
        sheet=Image.new("RGB",(1600,960),"white")
        for index,tile in enumerate(tiles[offset:offset+6]): sheet.paste(tile,((index%2)*800,(index//2)*320))
        sheet.save(gallery/'sheets'/f'sheet_{offset//6+1:03d}.jpg',quality=93)
    (gallery/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Course annotation review</title>'
        '<style>body{font-family:system-ui;max-width:1500px;margin:24px auto;background:#eef2f4}article{background:white;padding:12px;margin:18px 0}h3{margin:0 0 10px}</style>'
        '<h1>标注与困难样本复核</h1><p>绿色GT；青色预测；紫色复核区域。图像证据不自动等于错标。</p>'+''.join(entries))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=Path('resource/data'))
    commands=parser.add_subparsers(dest='stage',required=True)
    audit=commands.add_parser('audit'); audit.add_argument('--out-dir',type=Path,required=True); audit.add_argument('--raw-train',type=Path)
    ledger=commands.add_parser('ledger'); ledger.add_argument('--split',choices=['train','val'],required=True)
    ledger.add_argument('--predictions',type=Path,required=True); ledger.add_argument('--name',required=True); ledger.add_argument('--output',type=Path,required=True)
    review=commands.add_parser('review'); review.add_argument('--out-dir',type=Path,required=True)
    review.add_argument('--audit',type=Path,required=True); review.add_argument('--ledgers',type=Path,nargs='+',required=True)
    review.add_argument('--train-predictions',type=Path,required=True); review.add_argument('--val-predictions',type=Path,required=True)
    review.add_argument('--train-limit',type=int,default=140); review.add_argument('--val-limit',type=int,default=60)
    build=commands.add_parser('build'); build.add_argument('--review-manifest',type=Path,required=True)
    build.add_argument('--out-dir',type=Path,required=True); build.add_argument('--mode',choices=['baseline','labels','hard','random'],required=True)
    args=parser.parse_args(); data_root=args.data_root.resolve()
    if args.stage=='audit':
        result=audit_annotations(data_root,args.raw_train); write_json(args.out_dir/'audit.json',result)
        write_json(args.out_dir/'positive_negative_conflicts.json',
                   [row for row in result['issues'] if row['type']=='positive_negative_conflict'])
        with (args.out_dir/'unknown_image_class_pairs.csv').open('w',newline='') as stream:
            writer=csv.writer(stream); writer.writerow(['split','image_id','category_id'])
            for split in ('train','val'):
                data=load_coco(data_root/f'{split}.json'); positives=defaultdict(set)
                mapping={a['_category_id']:a['category_id'] for a in data['annotations']}
                for annotation in data['annotations']:
                    positives[annotation['image_id']].add(annotation['category_id'])
                for image in data['images']:
                    known=positives[image['id']] | {mapping[c] for c in image.get('neg_category_ids',[]) if c in mapping}
                    for category in data['categories']:
                        if category['id'] not in known: writer.writerow([split,image['id'],category['id']])
        print(json.dumps(result['splits'],indent=2))
    elif args.stage=='ledger':
        result=error_candidates(data_root/f'{args.split}.json',args.predictions,args.split,args.name)
        write_json(args.output,result);print(json.dumps({k:v for k,v in result.items() if k!='events'},indent=2))
    elif args.stage=='review':
        if not 0 <= args.train_limit <= 140 or not 0 <= args.val_limit <= 60:
            parser.error('review limits must be train<=140 and val<=60')
        events=json.loads(args.audit.read_text())['issues']
        for path in args.ledgers: events+=json.loads(path.read_text())['events']
        reviews=select_review_images(data_root,events,args.train_limit,args.val_limit)
        previous={}
        corrections=[]
        old=args.out_dir/'review_manifest.json'
        if old.exists():
            saved=json.loads(old.read_text())
            if saved['source_fingerprints'] != dataset_fingerprint(data_root):
                raise ValueError('cannot reuse reviews after a source dataset change')
            previous={r['review_id']:r for r in saved['reviews']}
            corrections=saved.get('corrections',[])
        for row in reviews:
            for key in ('status','reason','reviewer','reviewed','review_evidence'):
                if key in previous.get(row['review_id'],{}): row[key]=previous[row['review_id']][key]
        render_review(data_root,args.out_dir,reviews,{'train':args.train_predictions,'val':args.val_predictions})
        manifest={'source_fingerprints':dataset_fingerprint(data_root),'reviews':reviews,'corrections':corrections,
                  'policy':'Only visually approved train changes; unknown and ambiguous items stay unchanged'}
        write_json(args.out_dir/'review_manifest.json',manifest)
        print(json.dumps(dict(Counter(r['split'] for r in reviews))))
    else:
        result=build_derived_dataset(data_root,args.out_dir,json.loads(args.review_manifest.read_text()),args.mode)
        print(json.dumps({'mode':args.mode,'train_images':result['train_images'],'corrections':len(result['applied_corrections']),
                          'repeats':len(result['lineage']),'validation_ok':result['validation']['ok']}))


if __name__=='__main__': main()
