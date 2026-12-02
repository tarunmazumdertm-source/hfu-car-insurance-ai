"""Generate synthetic German BIO-tagged examples for text-field extraction.
These are controlled artificial sentences, not real customer data or CarDD image annotations.
"""
from pathlib import Path
import argparse,json,random

EXAMPLES=[
 ("Der Kratzer befindet sich an der linken Tür.", ["Der","Kratzer","befindet","sich","an","der","linken","Tür."], ["O","B-DAMAGE","O","O","O","O","B-SIDE","B-PART"]),
 ("An der rechten Tür ist eine Delle sichtbar.", ["An","der","rechten","Tür","ist","eine","Delle","sichtbar."], ["O","O","B-SIDE","B-PART","O","O","B-DAMAGE","O"]),
 ("Die vordere Stoßstange hat einen Riss.", ["Die","vordere","Stoßstange","hat","einen","Riss."], ["O","O","B-PART","O","O","B-DAMAGE"]),
 ("Ein Kratzer ist an der Motorhaube links zu sehen.", ["Ein","Kratzer","ist","an","der","Motorhaube","links","zu","sehen."], ["O","B-DAMAGE","O","O","O","B-PART","B-SIDE","O","O"]),
 ("Die Windschutzscheibe ist gesprungen.", ["Die","Windschutzscheibe","ist","gesprungen."], ["O","B-PART","O","B-DAMAGE"]),
 ("Der rechte Scheinwerfer ist beschädigt.", ["Der","rechte","Scheinwerfer","ist","beschädigt."], ["O","B-SIDE","B-PART","O","B-DAMAGE"]),
 ("Am Reifen ist eine Beule zu erkennen.", ["Am","Reifen","ist","eine","Beule","zu","erkennen."], ["O","B-PART","O","O","B-DAMAGE","O","O"]),
 ("Die Heckstoßstange ist zerkratzt.", ["Die","Heckstoßstange","ist","zerkratzt."], ["O","B-PART","O","B-DAMAGE"]),
 ("An der linken Autotür ist eine Schramme.", ["An","der","linken","Autotür","ist","eine","Schramme."], ["O","O","B-SIDE","B-PART","O","O","B-DAMAGE"]),
 ("Die rechte Seite des Fahrzeugs zeigt einen Sprung.", ["Die","rechte","Seite","des","Fahrzeugs","zeigt","einen","Sprung."], ["O","B-SIDE","B-PART","O","O","O","O","B-DAMAGE"]),
]
# Train uses first six writing styles, validation uses two, test uses two held-out styles.
SPLITS={"train":EXAMPLES[:6],"val":EXAMPLES[6:8],"test":EXAMPLES[8:]}
p=argparse.ArgumentParser(); p.add_argument("--output-dir",default="data/synthetic/ner"); p.add_argument("--seed",type=int,default=42); a=p.parse_args()
out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
for split,records in SPLITS.items():
    shuffled=list(records); random.Random(a.seed+len(split)).shuffle(shuffled)
    payload=[{"tokens":tokens,"tags":tags,"source":"synthetic_template_not_real_claim","text":text} for text,tokens,tags in shuffled]
    (out/f"{split}.jsonl").write_text("\n".join(json.dumps(x,ensure_ascii=False) for x in payload)+"\n",encoding="utf-8")
    print(split,len(payload))
print("IMPORTANT: this is a small synthetic seed set for code-path testing only. It is not sufficient to claim robust German NER performance. Expand, review and hold out real or independently authored examples before evaluation.")
