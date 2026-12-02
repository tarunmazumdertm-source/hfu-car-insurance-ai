from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from transformers import AutoTokenizer
from ..device import get_device
from ..models.multimodal import MultimodalMatcher

ID2LABEL={0:"match",1:"mismatch",2:"partial"}
class FusionPredictor:
    def __init__(self, checkpoint: str, calibration_json: str | None = None):
        data=torch.load(checkpoint,map_location="cpu",weights_only=False)
        self.device=get_device(); self.model_name=data["model_name"]; self.fusion=data["fusion"]; self.image_size=int(data.get("image_size",224))
        self.tokenizer=AutoTokenizer.from_pretrained(self.model_name)
        self.temperature=1.0
        if calibration_json:
            import json
            calibration=json.loads(Path(calibration_json).read_text(encoding="utf-8"))
            self.temperature=float(calibration.get("temperature",1.0))
        self.model=MultimodalMatcher(self.model_name,self.fusion,pretrained_image=False).to(self.device)
        self.model.load_state_dict(data["model_state_dict"]); self.model.eval()
    @torch.no_grad()
    def predict(self,image:Image.Image,text:str):
        resized=TF.resize(image.convert("RGB"),[self.image_size,self.image_size],interpolation=InterpolationMode.BILINEAR)
        x=TF.normalize(TF.to_tensor(resized),mean=[0.485,0.456,0.406],std=[0.229,0.224,0.225]).unsqueeze(0).to(self.device)
        tokens=self.tokenizer(text,return_tensors="pt",truncation=True,max_length=96,padding="max_length")
        ids=tokens["input_ids"].to(self.device); mask=tokens["attention_mask"].to(self.device)
        logits=self.model(x,ids,mask); raw_probs=torch.softmax(logits,dim=1)[0].cpu().tolist()
        probs=torch.softmax(logits/self.temperature,dim=1)[0].cpu().tolist()
        index=int(torch.argmax(logits,dim=1).item())
        return {"model_name":f"multimodal_{self.fusion}","consistency":ID2LABEL[index],"raw_softmax_score":float(raw_probs[index]),"calibrated_confidence":float(probs[index]),"temperature":self.temperature,"probabilities":{ID2LABEL[i]:float(v) for i,v in enumerate(probs)},"is_automated":True,"calibrated":bool(calibration_json),"notes":["Calibration must be validated on representative data. Synthetic validation calibration does not establish real-claim calibration."]}
