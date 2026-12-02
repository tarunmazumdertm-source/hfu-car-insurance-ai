import json
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

FUSION_LABELS={"match":0,"mismatch":1,"partial":2}

class ClaimPairDataset(Dataset):
    def __init__(self,jsonl_path,images_dir,tokenizer,image_size=224):
        self.rows=[json.loads(line) for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if line.strip()]
        self.images_dir=Path(images_dir); self.tokenizer=tokenizer; self.image_size=int(image_size)
        for i,row in enumerate(self.rows):
            if row.get("label") not in FUSION_LABELS:
                raise ValueError(f"Unknown fusion label in {jsonl_path}, row {i}: {row.get('label')}")
    def __len__(self): return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        path=self.images_dir/row["file_name"]
        if not path.exists():
            matches=list(self.images_dir.rglob(Path(row["file_name"]).name))
            if len(matches)!=1: raise FileNotFoundError(f"Cannot uniquely resolve {row['file_name']}")
            path=matches[0]
        image=Image.open(path).convert("RGB")
        image=TF.resize(image,[self.image_size,self.image_size],interpolation=InterpolationMode.BILINEAR)
        image=TF.normalize(TF.to_tensor(image),mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225])
        encoded=self.tokenizer(row["description_de"],truncation=True,max_length=96,padding="max_length",return_tensors="pt")
        return image,encoded["input_ids"].squeeze(0),encoded["attention_mask"].squeeze(0),FUSION_LABELS[row["label"]]

def collate_claim_pairs(batch):
    import torch
    images,ids,masks,labels=zip(*batch)
    return torch.stack(images),torch.stack(ids),torch.stack(masks),torch.tensor(labels,dtype=torch.long)
