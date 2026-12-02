from pathlib import Path
import argparse,json
from collections import Counter

p=argparse.ArgumentParser(description="Inspect local CarDD COCO files without changing the source dataset.")
p.add_argument("--root",required=True); a=p.parse_args()
root=Path(a.root).expanduser().resolve()
if not root.exists(): raise SystemExit(f"Dataset root does not exist: {root}")
json_files=sorted(root.rglob("*.json")); spreadsheets=sorted(list(root.rglob("*.xlsx"))+list(root.rglob("*.xls")))
print("ROOT:",root); print("JSON files:",len(json_files))
for path in json_files:
    try:
        data=json.loads(path.read_text(encoding="utf-8"))
        if all(k in data for k in ("images","annotations","categories")):
            cats={int(c["id"]):c["name"] for c in data["categories"]}
            counts=Counter(cats.get(int(x["category_id"]),f"unknown:{x['category_id']}") for x in data["annotations"])
            missing=[]
            for im in data["images"]:
                target=root/im["file_name"]
                if not target.exists():
                    matches=list(root.rglob(Path(im["file_name"]).name))
                    if len(matches)!=1: missing.append(im["file_name"])
            print("\nCOCO:",path)
            print("images:",len(data["images"]),"annotations:",len(data["annotations"]))
            print("categories:",cats)
            print("annotation counts:",dict(counts))
            print("unresolved image paths:",len(missing),missing[:5])
            print("first image:",data["images"][0] if data["images"] else None)
        else: print("JSON (not COCO):",path)
    except Exception as exc: print("ERROR:",path,exc)
print("\nSpreadsheet metadata files:")
for path in spreadsheets: print(" -",path)
if not json_files: print("No JSON files found. Check the extraction path or contact the dataset authors.")
