"""Cross-attention Transformer for longitudinal mammograms + clinical variables (Long et al., SPIE 2025).

Each of the 4 images (baseline CC/MLO, follow-up CC/MLO) -> shared Swin-L backbone -> shared self-attention.
Cross-attention baseline CC <- follow-up CC and baseline MLO <- follow-up MLO (temporal features per view),
then CC <- MLO (image features, averaged over tokens). Clinical variables -> MLP -> projection; final
cross-attention image <- clinical; LayerNorm + linear head -> 2 logits.
"""
import timm
import torch
import torch.nn.functional as F
from torch import nn


class CrossAttention(nn.Module):
    """Multi-head attention with queries from x and keys/values from context, then residual + LayerNorm."""

    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, d_model // num_heads
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def _heads(self, t):
        b, n, _ = t.shape
        return t.view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x, context):
        b, n, d = x.shape
        q, k, v = self._heads(self.query(x)), self._heads(self.key(context)), self._heads(self.value(context))
        attn = F.softmax(q @ k.transpose(-2, -1) / self.head_dim ** 0.5, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, d)
        return self.norm(out + x)


class SelfAttention(CrossAttention):
    def forward(self, x):
        return super().forward(x, x)


class QuadView(nn.Module):
    def __init__(self, clinical_dim, backbone="swin_large_patch4_window12_384", img_size=384, pretrained=True,
                 num_heads=8, num_classes=2):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, img_size=img_size, num_classes=0)
        d = self.backbone.num_features
        self.self_attention = SelfAttention(d, num_heads)
        self.cc_attention = CrossAttention(d, num_heads)        # baseline CC <- follow-up CC
        self.mlo_attention = CrossAttention(d, num_heads)       # baseline MLO <- follow-up MLO
        self.image_attention = CrossAttention(d, num_heads)     # CC <- MLO
        self.clinical_attention = CrossAttention(d, num_heads)  # image <- clinical
        self.clinical_mlp = nn.Sequential(
            nn.Linear(clinical_dim, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3))
        self.clinical_projection = nn.Linear(64, d)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, num_classes))

    def forward(self, images, clinical):
        """images [B, 4, 3, H, W] (baseline CC, baseline MLO, follow-up CC, follow-up MLO); clinical [B, F]."""
        b = images.shape[0]
        f = self.backbone.forward_features(images.flatten(0, 1))   # all 4 views in one pass
        if f.dim() == 4:                                            # [B*4, h, w, C] -> [B*4, h*w, C]
            f = f.flatten(1, 2)
        f = self.self_attention(f).unflatten(0, (b, 4))
        cc = self.cc_attention(f[:, 0], f[:, 2])
        mlo = self.mlo_attention(f[:, 1], f[:, 3])
        img = self.image_attention(cc, mlo).mean(dim=1, keepdim=True)              # [B, 1, C]
        clin = self.clinical_projection(self.clinical_mlp(clinical)).unsqueeze(1)  # [B, 1, C]
        fused = self.clinical_attention(img, clin).squeeze(1)
        return self.head(fused)
