from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from ..device import get_device
from ..models.unet import UNet
from ..models.deeplab import build_deeplabv3plus
from ..data.cardd import CLASS_NAMES

class SegmentationPredictor:
    def __init__(self, checkpoint: str, architecture: str = "unet", image_size: int = 384):
        self.device = get_device()
        self.image_size = image_size
        self.architecture = architecture
        self.model = UNet(num_classes=len(CLASS_NAMES)) if architecture == "unet" else build_deeplabv3plus(len(CLASS_NAMES))
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state.get("model_state_dict", state))
        self.imagenet_normalized = bool(state.get("imagenet_normalized", False))
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, image: Image.Image):
        original_size = image.size
        resized = TF.resize(image.convert("RGB"), [self.image_size, self.image_size], interpolation=InterpolationMode.BILINEAR)
        x = TF.to_tensor(resized).unsqueeze(0).to(self.device)
        if self.imagenet_normalized:
            mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
            x = (x - mean) / std
        output = self.model(x)
        if isinstance(output, dict):
            output = output["out"]
        mask = output.argmax(dim=1)[0].detach().cpu().byte()
        present = sorted(set(mask.unique().tolist()) - {0})
        classes = [CLASS_NAMES[i] for i in present if i < len(CLASS_NAMES)]
        return {"damage_detected": bool(classes), "damage_classes": classes, "mask": mask, "original_size": original_size, "model_name": self.architecture}
