import torch
from car_insurance_sba.models.unet import UNet
from car_insurance_sba.models.fusion import ConcatenationFusion, CrossAttentionFusion

def test_unet_output_shape():
    model = UNet(num_classes=7, base_channels=8)
    x = torch.randn(1, 3, 128, 128)
    assert model(x).shape == (1, 7, 128, 128)

def test_concat_fusion_shape():
    model = ConcatenationFusion(64, 768, hidden_dim=128, num_classes=3)
    assert model(torch.randn(2, 64), torch.randn(2, 768)).shape == (2, 3)

def test_cross_attention_fusion_shape():
    model = CrossAttentionFusion(128, 768, hidden_dim=128, num_heads=4, num_classes=3)
    image = torch.randn(2, 49, 128)
    text = torch.randn(2, 12, 768)
    pad = torch.zeros(2, 12, dtype=torch.bool)
    assert model(image, text, pad).shape == (2, 3)
