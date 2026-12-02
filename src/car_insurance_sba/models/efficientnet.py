from torchvision.models import efficientnet_b0
from torch import nn

def build_efficientnet_b0(num_classes: int = 3, pretrained: bool = False):
    from torchvision.models import EfficientNet_B0_Weights
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model
