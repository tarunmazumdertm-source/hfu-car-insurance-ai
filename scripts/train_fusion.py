import argparse,json,random
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from car_insurance_sba.data.multimodal import ClaimPairDataset, collate_claim_pairs, FUSION_LABELS
from car_insurance_sba.device import get_device
from car_insurance_sba.models.multimodal import MultimodalMatcher
p=argparse.ArgumentParser(description="Train a multimodal image-text matcher on synthetic CarDD-derived pairs.")
p.add_argument("--train-jsonl",required=True); p.add_argument("--validation-jsonl",required=True); p.add_argument("--test-jsonl",required=True)
p.add_argument("--images-dir",required=True); p.add_argument("--model-name",default="deepset/gbert-base")
p.add_argument("--fusion",choices=["concat","cross_attention"],default="cross_attention")
p.add_argument("--epochs",type=int,default=3); p.add_argument("--batch-size",type=int,default=2); p.add_argument("--learning-rate",type=float,default=1e-5); p.add_argument("--image-size",type=int,default=224); p.add_argument("--output",default="models/checkpoints/fusion_model.pt")
a=p.parse_args()
tok=AutoTokenizer.from_pretrained(a.model_name)
train=DataLoader(ClaimPairDataset(a.train_jsonl,a.images_dir,tok,a.image_size),batch_size=a.batch_size,shuffle=True,collate_fn=collate_claim_pairs)
val=DataLoader(ClaimPairDataset(a.validation_jsonl,a.images_dir,tok,a.image_size),batch_size=a.batch_size,collate_fn=collate_claim_pairs)
test=DataLoader(ClaimPairDataset(a.test_jsonl,a.images_dir,tok,a.image_size),batch_size=a.batch_size,collate_fn=collate_claim_pairs)
device=get_device(); model=MultimodalMatcher(a.model_name,a.fusion,pretrained_image=True).to(device)
opt=torch.optim.AdamW(model.parameters(),lr=a.learning_rate); loss_fn=torch.nn.CrossEntropyLoss(); best=-1

def evaluate(loader):
    model.eval(); ys=[]; ps=[]; losses=[]
    with torch.no_grad():
        for images,ids,mask,y in loader:
            images,ids,mask,y=images.to(device),ids.to(device),mask.to(device),y.to(device)
            logits=model(images,ids,mask); losses.append(loss_fn(logits,y).item()); ys.extend(y.cpu().tolist()); ps.extend(logits.argmax(1).cpu().tolist())
    return {"loss":float(np.mean(losses)),"accuracy":accuracy_score(ys,ps),"macro_f1":f1_score(ys,ps,average="macro",zero_division=0),"report":classification_report(ys,ps,zero_division=0,output_dict=True)}
for epoch in range(1,a.epochs+1):
    model.train(); running=[]
    for images,ids,mask,y in train:
        images,ids,mask,y=images.to(device),ids.to(device),mask.to(device),y.to(device)
        opt.zero_grad(set_to_none=True); logits=model(images,ids,mask); loss=loss_fn(logits,y); loss.backward(); opt.step(); running.append(loss.item())
    vm=evaluate(val); print(f"epoch={epoch} train_loss={np.mean(running):.4f} val_macro_f1={vm['macro_f1']:.4f}")
    if vm["macro_f1"]>best:
        best=vm["macro_f1"]; out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
        torch.save({"model_state_dict":model.state_dict(),"fusion":a.fusion,"model_name":a.model_name,"image_size":a.image_size,"label_map":FUSION_LABELS},out)
ckpt=torch.load(a.output,map_location=device,weights_only=False); model.load_state_dict(ckpt["model_state_dict"])
print("HELD-OUT TEST:",evaluate(test))
print("WARNING: this is synthetic-pair performance only. It does not validate real customer claim consistency.")
