from pathlib import Path
import argparse
import hashlib
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from torchvision.models import EfficientNet_B0_Weights
from car_insurance_sba.device import get_device
from car_insurance_sba.models.efficientnet import build_efficientnet_b0

LABELS=["small","medium","large"]
WEIGHTS=EfficientNet_B0_Weights.DEFAULT
MEAN=WEIGHTS.transforms().mean
STD=WEIGHTS.transforms().std
class SeverityDataset(Dataset):
    def __init__(self,frame,image_size=224): self.frame=frame.reset_index(drop=True); self.size=image_size
    def __len__(self): return len(self.frame)
    def __getitem__(self,i):
        row=self.frame.iloc[i]; image=Image.open(row.image_path).convert("RGB")
        image=TF.resize(image,[self.size,self.size],interpolation=InterpolationMode.BILINEAR)
        x=TF.normalize(TF.to_tensor(image),mean=MEAN,std=STD)
        return x,LABELS.index(row.label)

p=argparse.ArgumentParser(description="Train EfficientNet-B0 only on independently verified severity labels.")
p.add_argument("--labels-csv",required=True); p.add_argument("--epochs",type=int,default=8); p.add_argument("--batch-size",type=int,default=8); p.add_argument("--output",default="models/checkpoints/efficientnet_severity.pt"); a=p.parse_args()
df=pd.read_csv(a.labels_csv)
required={"image_path","label","split"}
if not required.issubset(df.columns): raise SystemExit(f"CSV must contain columns: {sorted(required)}")
if not set(df.label).issubset(LABELS): raise SystemExit(f"Labels must be from {LABELS}")
if not {"train","val","test"}.issubset(set(df.split)): raise SystemExit("CSV must include train, val and test splits")
# Prevent exact duplicate image content from crossing the train/validation/test boundary.
hashes = {}
for row in df.itertuples(index=False):
    image_path = Path(row.image_path).expanduser().resolve()
    if not image_path.is_file():
        raise SystemExit(f"Missing image path: {image_path}")
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    hashes.setdefault(digest, set()).add(row.split)
leaks = [digest for digest, splits in hashes.items() if len(splits) > 1]
if leaks:
    raise SystemExit(f"Exact duplicate image content crosses data splits ({len(leaks)} hashes). Fix the CSV before training.")
train=DataLoader(SeverityDataset(df[df.split=="train"]),batch_size=a.batch_size,shuffle=True)
val=DataLoader(SeverityDataset(df[df.split=="val"]),batch_size=a.batch_size)
test=DataLoader(SeverityDataset(df[df.split=="test"]),batch_size=a.batch_size)
device=get_device(); model=build_efficientnet_b0(3,pretrained=True).to(device)
opt=torch.optim.AdamW(model.parameters(),lr=1e-4); loss_fn=torch.nn.CrossEntropyLoss(); best=float("inf")
def evaluate(loader):
    model.eval(); ys=[]; ps=[]; losses=[]
    with torch.no_grad():
        for x,y in loader:
            x,y=x.to(device),y.to(device); logits=model(x); losses.append(loss_fn(logits,y).item()); ys.extend(y.cpu().tolist()); ps.extend(logits.argmax(1).cpu().tolist())
    return float(sum(losses)/max(len(losses),1)),ys,ps
for epoch in range(1,a.epochs+1):
    model.train(); total=[]
    for x,y in train:
        x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True); loss=loss_fn(model(x),y); loss.backward(); opt.step(); total.append(loss.item())
    vloss,vy,vp=evaluate(val); print(f"epoch={epoch} train_loss={sum(total)/max(len(total),1):.4f} val_loss={vloss:.4f} val_macro_f1={f1_score(vy,vp,average='macro',zero_division=0):.4f}")
    if vloss<best:
        best=vloss; out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); torch.save({"model_state_dict":model.state_dict(),"labels":LABELS},out)
ckpt=torch.load(a.output,map_location="cpu",weights_only=False); model.load_state_dict(ckpt["model_state_dict"])
tloss,ty,tp=evaluate(test)
print("HELD-OUT TEST loss:",tloss)
print("HELD-OUT TEST accuracy:",accuracy_score(ty,tp))
print("HELD-OUT TEST macro F1:",f1_score(ty,tp,average="macro",zero_division=0))
print("Confusion matrix:\n",confusion_matrix(ty,tp,labels=[0,1,2]))
print(classification_report(ty,tp,labels=[0,1,2],target_names=LABELS,zero_division=0))
print("Reminder: these labels must be visually verified and are not repair-cost estimates.")
