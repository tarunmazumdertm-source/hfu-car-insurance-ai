from pathlib import Path
import argparse, hashlib, json, random
import pandas as pd

p=argparse.ArgumentParser(description="Create a deterministic image-level manifest and merged COCO JSON.")
p.add_argument("--annotations")
p.add_argument("--train-json"); p.add_argument("--val-json"); p.add_argument("--test-json")
p.add_argument("--images-dir",required=True)
p.add_argument("--output",default="data/manifests/cardd_manifest.csv")
p.add_argument("--merged-json",default="data/manifests/cardd_merged_annotations.json")
p.add_argument("--seed",type=int,default=42)
p.add_argument("--ratios",nargs=3,type=float,default=[0.70,0.20,0.10])
a=p.parse_args()
root=Path(a.images_dir).expanduser().resolve()
if not root.exists(): raise SystemExit(f"Images directory not found: {root}")
records=[]; merged={"info":{"description":"Merged CarDD COCO annotation file; generated locally from authorised source annotations."},"images":[],"annotations":[],"categories":[]}

def load_json(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def resolve(name):
    path=root/name
    if path.exists(): return path
    matches=list(root.rglob(Path(name).name))
    if len(matches)==1: return matches[0]
    raise SystemExit(f"Cannot uniquely resolve image path: {name}")

if all([a.train_json,a.val_json,a.test_json]):
    all_cats=None; next_image=1; next_ann=1
    for split, filename in [("train",a.train_json),("val",a.val_json),("test",a.test_json)]:
        data=load_json(filename)
        cats=sorted(data["categories"],key=lambda c:int(c["id"]))
        signature=[(int(c["id"]),str(c["name"])) for c in cats]
        if all_cats is None:
            all_cats=signature; merged["categories"]=[dict(c) for c in cats]
        elif signature != all_cats: raise SystemExit("Category definitions differ between split JSONs; inspect and reconcile manually.")
        id_map={}
        for im in data["images"]:
            new_id=next_image; next_image+=1; id_map[int(im["id"])]=new_id
            row=dict(im); row["original_image_id"]=int(im["id"]); row["id"]=new_id
            merged["images"].append(row)
            records.append({"image_id":new_id,"original_image_id":int(im["id"]),"file_name":im["file_name"],"split":split,"annotation_file":str(Path(filename).resolve())})
        for ann in data["annotations"]:
            row=dict(ann); row["id"]=next_ann; next_ann+=1; row["image_id"]=id_map[int(ann["image_id"])]
            merged["annotations"].append(row)
elif a.annotations:
    data=load_json(a.annotations)
    merged=data
    for im in data["images"]: records.append({"image_id":int(im["id"]),"original_image_id":int(im["id"]),"file_name":im["file_name"],"split":"", "annotation_file":str(Path(a.annotations).resolve())})
    # Group exact duplicates so they cannot cross the generated splits.
    groups={}
    for row in records:
        digest=hashlib.sha256(resolve(row["file_name"]).read_bytes()).hexdigest()
        row["sha256"]=digest; groups.setdefault(digest,[]).append(row)
    unique=list(groups.values()); random.Random(a.seed).shuffle(unique)
    ratios=a.ratios
    if abs(sum(ratios)-1.0)>1e-6 or min(ratios)<=0: raise SystemExit("Split ratios must be positive and sum to 1.0")
    n=len(unique); ntr=int(n*ratios[0]); nval=int(n*ratios[1])
    for split, chunk in [("train",unique[:ntr]),("val",unique[ntr:ntr+nval]),("test",unique[ntr+nval:])]:
        for group in chunk:
            for row in group: row["split"]=split
else:
    raise SystemExit("Provide --annotations OR all of --train-json, --val-json and --test-json")

# Hash exact bytes in every mode; fail if duplicates appear in multiple splits.
by_hash={}
for row in records:
    digest=row.get("sha256") or hashlib.sha256(resolve(row["file_name"]).read_bytes()).hexdigest()
    row["sha256"]=digest; by_hash.setdefault(digest,set()).add(row["split"])
conflicts=[k for k,v in by_hash.items() if len(v)>1]
if conflicts: raise SystemExit(f"Exact duplicate files cross splits ({len(conflicts)} hashes). Resolve before training.")
split_counts={split:sum(1 for row in records if row["split"]==split) for split in ["train","val","test"]}
if any(count == 0 for count in split_counts.values()): raise SystemExit(f"Train/val/test splits must all be non-empty; got {split_counts}")
if len({r["image_id"] for r in records}) != len(records): raise SystemExit("Duplicate image IDs after split merge.")
manifest=Path(a.output); manifest.parent.mkdir(parents=True,exist_ok=True)
merged_path=Path(a.merged_json); merged_path.parent.mkdir(parents=True,exist_ok=True)
pd.DataFrame(records).sort_values(["split","image_id"]).to_csv(manifest,index=False)
merged_path.write_text(json.dumps(merged),encoding="utf-8")
print("Manifest:",manifest.resolve())
print(pd.DataFrame(records).groupby("split").size().to_string())
print("Merged COCO:",merged_path.resolve())
print("Exact duplicates are grouped/checked. Near-duplicate review is still required.")
