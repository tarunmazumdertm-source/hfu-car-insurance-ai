"""Generate synthetic damage-type text pairs from image-level CarDD annotations.
Vehicle-part and side descriptions are intentionally not fabricated because the CarDD
COCO categories do not by themselves establish those labels.
"""
from pathlib import Path
import argparse,json,random
from collections import defaultdict
from car_insurance_sba.data.cardd import read_coco, normalize_category

TEMPLATES={
 "dent":["Am Fahrzeug ist eine Beule sichtbar.","Die Karosserie hat eine Delle.","Ich habe eine eingedrückte Stelle am Auto bemerkt.","Es gibt einen sichtbaren Blechschaden."],
 "scratch":["Am Fahrzeug ist ein Kratzer sichtbar.","Der Lack wurde zerkratzt.","Ich habe Kratzer an meinem Auto entdeckt.","Die Oberfläche hat eine Schramme."],
 "crack":["Am Fahrzeug ist ein Riss sichtbar.","Ein Bauteil des Autos ist gerissen.","Ich sehe einen deutlichen Riss am Fahrzeug.","Das Material zeigt einen Sprung."],
 "glass_shatter":["Die Autoscheibe ist zerbrochen.","Das Glas am Fahrzeug ist beschädigt und gesplittert.","Eine Scheibe des Autos ist zersprungen.","Es gibt Glasschaden am Fahrzeug."],
 "lamp_broken":["Eine Fahrzeugleuchte ist beschädigt.","Die Lampe am Auto ist kaputt.","Ein Licht am Fahrzeug funktioniert wegen eines Schadens nicht.","Das Leuchtengehäuse ist gebrochen."],
 "tire_flat":["Ein Autoreifen ist platt.","Der Reifen am Fahrzeug ist beschädigt.","Ich habe einen platten Reifen.","Ein Reifen verliert sichtbar Luft."],
}
LABELS={"match":0,"mismatch":1,"partial":2}
p=argparse.ArgumentParser()
p.add_argument("--annotations",required=True); p.add_argument("--manifest",required=True); p.add_argument("--output-dir",default="data/synthetic/claim_pairs"); p.add_argument("--seed",type=int,default=42)
a=p.parse_args()
import pandas as pd
ann=read_coco(a.annotations); manifest=pd.read_csv(a.manifest)
cat_names={int(c["id"]):normalize_category(c["name"]) for c in ann["categories"]}
image_categories=defaultdict(set)
for x in ann["annotations"]: image_categories[int(x["image_id"])].add(cat_names[int(x["category_id"])])
if not image_categories: raise SystemExit("No image-level annotations found.")
rng=random.Random(a.seed); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
# Hold out template styles by split to reduce exact template leakage.
template_idx={"train":[0,1],"val":[2],"test":[3]}
rows={"train":[],"val":[],"test":[]}
for row in manifest.to_dict("records"):
    split=row["split"]; image_id=int(row["image_id"]); cats=sorted(image_categories.get(image_id,set()) & set(TEMPLATES))
    if not cats: continue
    chosen=cats[0]
    templates=template_idx[split]
    text=TEMPLATES[chosen][rng.choice(templates)]
    outcome="partial" if len(cats)>1 else "match"
    rows[split].append({"claim_id":f"SYN-{image_id}-M","image_id":image_id,"file_name":row["file_name"],"description_de":text,"label":outcome,"label_id":LABELS[outcome],"source":"synthetic_from_damage_category","damage_type":chosen,"image_damage_categories":cats})
    negatives=[c for c in TEMPLATES if c not in cats]
    if negatives:
        wrong=rng.choice(negatives); neg_text=TEMPLATES[wrong][rng.choice(templates)]
        rows[split].append({"claim_id":f"SYN-{image_id}-X","image_id":image_id,"file_name":row["file_name"],"description_de":neg_text,"label":"mismatch","label_id":LABELS["mismatch"],"source":"synthetic_from_damage_category","damage_type":wrong})
for split in rows:
    (out/f"{split}.jsonl").write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in rows[split])+"\n",encoding="utf-8")
    print(split,"pairs",len(rows[split]))
print("Synthetic task only: this tests damage-type matching, not real German claims or visual vehicle-part matching.")
