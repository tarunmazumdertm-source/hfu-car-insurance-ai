import torch
from torch import nn

class ConcatenationFusion(nn.Module):
    def __init__(self, image_dim: int, text_dim: int, hidden_dim: int = 256, num_classes: int = 3):
        super().__init__()
        self.image_proj = nn.Linear(image_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden_dim, num_classes))
    def forward(self, image_features, text_features):
        image_vec = self.image_proj(image_features)
        text_vec = self.text_proj(text_features)
        return self.classifier(torch.cat([image_vec, text_vec], dim=-1))

class CrossAttentionFusion(nn.Module):
    def __init__(self, image_dim: int, text_dim: int, hidden_dim: int = 256, num_heads: int = 4, num_classes: int = 3):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.image_proj = nn.Linear(image_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.image_to_text = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.text_to_image = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm_i = nn.LayerNorm(hidden_dim)
        self.norm_t = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden_dim, num_classes))
    def forward(self, image_tokens, text_tokens, text_padding_mask=None):
        image = self.image_proj(image_tokens)
        text = self.text_proj(text_tokens)
        image_context, _ = self.image_to_text(image, text, text, key_padding_mask=text_padding_mask, need_weights=False)
        text_context, _ = self.text_to_image(text, image, image, need_weights=False)
        image_pooled = self.norm_i(image + image_context).mean(dim=1)
        if text_padding_mask is None:
            text_pooled = self.norm_t(text + text_context).mean(dim=1)
        else:
            valid = (~text_padding_mask).unsqueeze(-1).to(text.dtype)
            text_pooled = (self.norm_t(text + text_context) * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return self.classifier(torch.cat([image_pooled, text_pooled], dim=-1))
