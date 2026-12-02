from pathlib import Path
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from car_insurance_sba.data.cardd import CarDDInstanceDataset, CLASS_NAMES
from car_insurance_sba.device import get_device
from car_insurance_sba.models.maskrcnn import build_maskrcnn


def collate(batch): return tuple(zip(*batch))

p = argparse.ArgumentParser(description="Train Mask R-CNN on permissioned CarDD polygon/bbox annotations.")
p.add_argument("--annotations", required=True)
p.add_argument("--images-dir", required=True)
p.add_argument("--manifest", required=True)
p.add_argument("--image-size", type=int, default=512)
p.add_argument("--batch-size", type=int, default=1)
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--learning-rate", type=float, default=1e-4)
p.add_argument("--pretrained", action="store_true", help="Initialise the COCO backbone/heads from TorchVision weights before replacing class heads.")
p.add_argument("--output", default="models/checkpoints/maskrcnn_cardd.pt")
a = p.parse_args()
df = pd.read_csv(a.manifest)
ids = df.image_id.astype(int).tolist()
ds = CarDDInstanceDataset(a.images_dir, a.annotations, ids, a.image_size)
train_idx = df.index[df.split == "train"].tolist()
train_loader = DataLoader(Subset(ds, train_idx), batch_size=a.batch_size, shuffle=True, num_workers=0, collate_fn=collate)
device = get_device()
model = build_maskrcnn(num_classes=len(CLASS_NAMES), pretrained=a.pretrained).to(device)
optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=a.learning_rate, momentum=0.9, weight_decay=0.0005)
for epoch in range(1, a.epochs + 1):
    model.train(); total = 0.0
    for images, targets in train_loader:
        images = [im.to(device) for im in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        total += float(loss.detach().cpu())
    print(f"epoch={epoch:03d} train_loss={total/max(len(train_loader),1):.4f}")
out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
torch.save({"model_state_dict": model.state_dict(), "class_names": CLASS_NAMES, "image_size": a.image_size}, out)
print("Saved training checkpoint:", out)
print("IMPORTANT: training completion is not an evaluation result. Run held-out COCO mAP evaluation before reporting model performance.")
