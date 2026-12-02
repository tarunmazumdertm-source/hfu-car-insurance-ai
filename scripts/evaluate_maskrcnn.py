import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader,Subset
from car_insurance_sba.data.cardd import CarDDInstanceDataset,CLASS_NAMES
from car_insurance_sba.device import get_device
from car_insurance_sba.models.maskrcnn import build_maskrcnn

def collate(batch): return tuple(zip(*batch))
p=argparse.ArgumentParser(description="Evaluate Mask R-CNN with COCO-style mAP using torchmetrics.")
p.add_argument("--annotations",required=True); p.add_argument("--images-dir",required=True); p.add_argument("--manifest",required=True); p.add_argument("--checkpoint",required=True); p.add_argument("--image-size",type=int,default=512); p.add_argument("--batch-size",type=int,default=1)
a=p.parse_args()
try:
    from torchmetrics.detection.mean_ap import MeanAveragePrecision
except ImportError as exc:
    raise SystemExit("Install torchmetrics[detection] and pycocotools from requirements-training.txt") from exc
frame=pd.read_csv(a.manifest); ids=frame.image_id.astype(int).tolist(); ds=CarDDInstanceDataset(a.images_dir,a.annotations,ids,a.image_size)
test_idx=frame.index[frame.split=="test"].tolist(); loader=DataLoader(Subset(ds,test_idx),batch_size=a.batch_size,collate_fn=collate)
device=get_device(); model=build_maskrcnn(len(CLASS_NAMES), pretrained=False).to(device)
ckpt=torch.load(a.checkpoint,map_location="cpu",weights_only=False); model.load_state_dict(ckpt.get("model_state_dict",ckpt)); model.eval()
metric=MeanAveragePrecision(box_format="xyxy",iou_type="segm")
with torch.no_grad():
    for images,targets in loader:
        preds=model([im.to(device) for im in images])
        preds=[{k:v.cpu() for k,v in p.items()} for p in preds]
        targets=[{k:v.cpu() for k,v in t.items()} for t in targets]
        metric.update(preds,targets)
print(metric.compute())
