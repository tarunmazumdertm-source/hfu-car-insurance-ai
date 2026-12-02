import argparse,json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from car_insurance_sba.models.multimodal import MultimodalMatcher
from car_insurance_sba.calibration import TemperatureScaler,expected_calibration_error,multiclass_brier_score
from car_insurance_sba.device import get_device
from car_insurance_sba.data.multimodal import ClaimPairDataset, collate_claim_pairs, FUSION_LABELS

p=argparse.ArgumentParser(description="Fit temperature scaling on a validation split only; write calibration parameters.")
p.add_argument("--validation-jsonl",required=True); p.add_argument("--images-dir",required=True); p.add_argument("--checkpoint",required=True); p.add_argument("--output",default="models/checkpoints/fusion_temperature.json"); a=p.parse_args()
ckpt=torch.load(a.checkpoint,map_location="cpu",weights_only=False)
tok=AutoTokenizer.from_pretrained(ckpt["model_name"])
ds=ClaimPairDataset(a.validation_jsonl,a.images_dir,tok,int(ckpt.get("image_size",224)))
loader=DataLoader(ds,batch_size=2,shuffle=False,collate_fn=collate_claim_pairs)
device=get_device(); model=MultimodalMatcher(ckpt["model_name"],ckpt["fusion"],pretrained_image=False).to(device); model.load_state_dict(ckpt["model_state_dict"]); model.eval()
logits_all=[]; labels_all=[]
with torch.no_grad():
    for images,ids,mask,y in loader:
        logits_all.append(model(images.to(device),ids.to(device),mask.to(device)).cpu()); labels_all.append(y)
logits=torch.cat(logits_all); labels=torch.cat(labels_all)
raw_probs=torch.softmax(logits,dim=-1)
scaler=TemperatureScaler().fit(logits,labels)
scaled_probs=scaler.predict_proba(logits)
result={"temperature":scaler.temperature,"validation_ece_before":expected_calibration_error(raw_probs,labels),"validation_ece_after":expected_calibration_error(scaled_probs,labels),"validation_brier_before":multiclass_brier_score(raw_probs,labels),"validation_brier_after":multiclass_brier_score(scaled_probs,labels),"calibration_split":"validation_only","label_map":FUSION_LABELS,"note":"Evaluate once on untouched test data after calibration. If ECE/Brier do not improve, do not claim calibration benefit."}
out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
