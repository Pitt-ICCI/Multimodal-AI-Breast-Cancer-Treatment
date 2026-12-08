import math

import timm
import torch
import torch.nn as nn


def temporal_positional_encoding(visit_times, d_model):
    """Build sinusoidal temporal encodings while ignoring padded visits."""
    batch_size, seq_len = visit_times.shape
    device = visit_times.device
    valid_mask = visit_times != -999.0

    pe = torch.zeros(batch_size, seq_len, d_model, device=device)
    valid_times = visit_times[valid_mask]
    div_term = torch.exp(
        torch.arange(0, d_model, 2, device=device) * (-math.log(10000.0) / d_model)
    )

    scaled_times = valid_times.unsqueeze(-1) * div_term
    pe_valid = torch.zeros((valid_times.shape[0], d_model), device=device)
    pe_valid[:, 0::2] = torch.sin(scaled_times)
    pe_valid[:, 1::2] = torch.cos(scaled_times)
    pe[valid_mask] = pe_valid
    return pe


class MultiViewEncoder(nn.Module):
    def __init__(self, embedding_dim=768, num_layers=1, num_heads=4, dropout=0.1):
        super().__init__()
        self.base_model = timm.create_model(
            "swinv2_tiny_window16_256",
            pretrained=True,
            img_size=256,
            num_classes=0,
        )
        self.fc = nn.Linear(768, embedding_dim)
        self.side_encodings = nn.Parameter(torch.randn(2, embedding_dim))

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln_x = nn.LayerNorm(embedding_dim)
        self.ln_y = nn.LayerNorm(embedding_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim * 2,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )
        self.embedding_dim = embedding_dim

    def forward(self, x, visit_times=None, seq_lengths=None, return_side_embeddings=False):
        del seq_lengths

        batch_size, seq_len, n_views, channels, height, width = x.shape
        if n_views != 4:
            raise ValueError("Expected 4 views ordered as [L-CC, R-CC, L-MLO, R-MLO].")

        x_2d = x.view(batch_size * seq_len, n_views, channels, height, width)
        x_cc_left = x_2d[:, 0]
        x_cc_right = x_2d[:, 1]
        x_mlo_left = x_2d[:, 2]
        x_mlo_right = x_2d[:, 3]

        feats_cc_left = self._extract_patch_features(x_cc_left)
        feats_cc_right = self._extract_patch_features(x_cc_right)
        feats_mlo_left = self._extract_patch_features(x_mlo_left)
        feats_mlo_right = self._extract_patch_features(x_mlo_right)

        side_left = self.side_encodings[0]
        side_right = self.side_encodings[1]
        feats_cc_left = feats_cc_left + side_left.unsqueeze(0).unsqueeze(1)
        feats_cc_right = feats_cc_right + side_right.unsqueeze(0).unsqueeze(1)
        feats_mlo_left = feats_mlo_left + side_left.unsqueeze(0).unsqueeze(1)
        feats_mlo_right = feats_mlo_right + side_right.unsqueeze(0).unsqueeze(1)

        feats_cc_left, feats_cc_right = self._cross_attention_pair(feats_cc_left, feats_cc_right)
        feats_mlo_left, feats_mlo_right = self._cross_attention_pair(feats_mlo_left, feats_mlo_right)

        cc_left = feats_cc_left.mean(dim=1).view(batch_size, seq_len, self.embedding_dim)
        cc_right = feats_cc_right.mean(dim=1).view(batch_size, seq_len, self.embedding_dim)
        mlo_left = feats_mlo_left.mean(dim=1).view(batch_size, seq_len, self.embedding_dim)
        mlo_right = feats_mlo_right.mean(dim=1).view(batch_size, seq_len, self.embedding_dim)

        left_breast = cc_left + mlo_left
        right_breast = cc_right + mlo_right
        feats_time = torch.cat([left_breast, right_breast], dim=-1)

        if visit_times is not None:
            tpe = temporal_positional_encoding(visit_times, feats_time.shape[-1])
            feats_time = feats_time + tpe

        feats_time = self.temporal_transformer(feats_time)
        combined_feats = feats_time.mean(dim=1)

        if return_side_embeddings:
            return combined_feats, (cc_left, cc_right, mlo_left, mlo_right)
        return combined_feats

    def _extract_patch_features(self, x_4d):
        feats = self.base_model.forward_features(x_4d)
        batch_patch, height_patch, width_patch, channels = feats.shape
        feats = feats.view(batch_patch, height_patch * width_patch, channels)
        feats = self.fc(feats)
        return feats

    def _cross_attention_pair(self, x, y):
        x_ln = self.ln_x(x)
        y_ln = self.ln_y(y)
        x_attn, _ = self.cross_attn(query=x_ln, key=y_ln, value=y_ln)
        y_attn, _ = self.cross_attn(query=y_ln, key=x_ln, value=x_ln)
        return x + x_attn, y + y_attn


class AdditiveHazardLayer(nn.Module):
    """
    year=1 => sigma(baseline)
    year=2 => sigma(baseline + inc_1)
    ...
    yields [B, num_years] in [0,1]
    """

    def __init__(self, embedding_dim, num_years=5):
        super().__init__()
        self.num_years = num_years
        self.baseline = nn.Linear(embedding_dim, 1)
        self.increments = nn.ModuleList(
            [nn.Linear(embedding_dim, 1) for _ in range(num_years - 1)]
        )

    def forward(self, x):
        baseline = self.baseline(x)
        hazards_list = [baseline]
        last_sum = baseline
        for inc_layer in self.increments:
            inc_val = inc_layer(x)
            next_sum = last_sum + inc_val
            hazards_list.append(next_sum)
            last_sum = next_sum
        hazards = torch.cat(hazards_list, dim=1)
        return torch.sigmoid(hazards)


class LTSA_Model(nn.Module):
    def __init__(self, embedding_dim=768, num_layers=2, num_heads=8, dropout=0.1):
        super().__init__()
        self.multi_view_encoder = MultiViewEncoder(embedding_dim, num_layers, num_heads, dropout)
        self.additive_hazard = AdditiveHazardLayer(embedding_dim * 2, num_years=5)

    def forward(self, images, visit_times, seq_lengths, return_side=False):
        if return_side:
            feats, side_tuple = self.multi_view_encoder(
                images,
                visit_times,
                seq_lengths,
                return_side_embeddings=True,
            )
        else:
            feats = self.multi_view_encoder(images, visit_times, seq_lengths)
            side_tuple = None

        hazards = self.additive_hazard(feats)
        if return_side:
            return hazards, side_tuple
        return hazards
