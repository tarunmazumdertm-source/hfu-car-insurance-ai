import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from transformers import AutoModel
from .fusion import ConcatenationFusion, CrossAttentionFusion

class ImageTokenEncoder(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights=ResNet18_Weights.DEFAULT if pretrained else None
        backbone=resnet18(weights=weights)
        self.features=nn.Sequential(backbone.conv1,backbone.bn1,backbone.relu,backbone.maxpool,backbone.layer1,backbone.layer2,backbone.layer3,backbone.layer4)
        self.out_dim=512
    def forward(self, images):
        x=self.features(images)
        return x.flatten(2).transpose(1,2)

class MultimodalMatcher(nn.Module):
    def __init__(self, model_name="deepset/gbert-base", fusion="cross_attention", pretrained_image=False, num_classes=3):
        super().__init__()
        self.image_encoder=ImageTokenEncoder(pretrained=pretrained_image)
        self.text_encoder=AutoModel.from_pretrained(model_name)
        text_dim=self.text_encoder.config.hidden_size
        if fusion == "concat":
            self.fusion=ConcatenationFusion(self.image_encoder.out_dim,text_dim,hidden_dim=256,num_classes=num_classes)
        elif fusion == "cross_attention":
            self.fusion=CrossAttentionFusion(self.image_encoder.out_dim,text_dim,hidden_dim=256,num_heads=4,num_classes=num_classes)
        else:
            raise ValueError("fusion must be concat or cross_attention")
        self.fusion_type=fusion
    def forward(self, images, input_ids, attention_mask):
        image_tokens=self.image_encoder(images)
        text_tokens=self.text_encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        if self.fusion_type == "concat":
            image_vec=image_tokens.mean(dim=1)
            mask=attention_mask.unsqueeze(-1).to(text_tokens.dtype)
            text_vec=(text_tokens*mask).sum(dim=1)/mask.sum(dim=1).clamp_min(1.0)
            return self.fusion(image_vec,text_vec)
        return self.fusion(image_tokens,text_tokens,text_padding_mask=attention_mask == 0)
