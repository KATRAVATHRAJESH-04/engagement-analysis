"""
video_temporal_transformer.py
=============================
Phase 4C & 4D: Video Temporal Transformer for Video-Only Engagement Analysis

Input Contract:
  features : [B, T=32, F=16] (float32, normalized canonical visual features)
  mask     : [B, T=32]       (uint8 or bool: 1=valid frame, 0=absent/padded)

Architecture:
  Linear Projection: 16 -> 128
  Temporal Positional Encoding: Sinusoidal, [1, 32, 128]
  Transformer Encoder: 3 layers, 4 heads, d_model=128, dim_feedforward=256, dropout=0.1
  Masked Key Padding: frame mask=0 masked out in self-attention
  Masked Temporal Average Pooling:
    valid = mask.float().unsqueeze(-1)
    pooled = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
  Classification Head: Linear(128, 4)
  Output: [B, 4] raw logits
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for fixed sequence length."""

    def __init__(self, d_model: int = 128, max_len: int = 64, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [B, T, d_model]
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class VideoTemporalTransformer(nn.Module):
    """
    Canonical Video Temporal Transformer for 4-class participant engagement analysis.

    Input:
        features: [B, 32, 16] float32
        mask:     [B, 32] uint8 or bool (optional, defaults to all 1s if omitted)
    Output:
        logits:   [B, 4] float32 (unnormalized logits for Very Low, Low, High, Very High)
    """

    def __init__(
        self,
        feature_dim: int = 16,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        num_classes: int = 4,
        max_seq_len: int = 32,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.d_model = d_model
        self.num_classes = num_classes

        # 1. Input Linear Projection
        self.input_projection = nn.Linear(feature_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)

        # 2. Positional Encoding
        self.pos_encoder = SinusoidalPositionalEncoding(d_model=d_model, max_len=max_seq_len, dropout=dropout)

        # 3. Transformer Encoder Layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True,  # Pre-LN for training stability
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 4. Pooling Norm & Classification Head
        self.head_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(d_model, num_classes)

        # Weight initialization
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(
        self,
        features: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass.
        Args:
            features: [B, T, 16] float32
            mask:     [B, T] uint8 / bool (1 = valid frame, 0 = absent/padded)
        Returns:
            logits:   [B, 4] float32
        """
        B, T, F = features.shape
        assert F == self.feature_dim, f"Expected feature_dim {self.feature_dim}, got {F}"

        # Default mask to all ones if not provided
        if mask is None:
            mask = torch.ones((B, T), dtype=torch.uint8, device=features.device)

        # Masked input enforcement: ensure features on mask==0 are strictly zero
        mask_f = mask.float().unsqueeze(-1)  # [B, T, 1]
        features = features * mask_f

        # 1. Linear Projection + Pre-Norm
        x = self.input_projection(features)  # [B, T, d_model]
        x = self.input_norm(x)

        # 2. Positional Encoding
        x = self.pos_encoder(x)  # [B, T, d_model]

        # 3. Self-Attention with Key Padding Mask
        # PyTorch convention: True indicates positions that should be masked/ignored
        key_padding_mask = (mask == 0)  # [B, T] bool

        # Robustness safeguard: If an entire sequence is masked (all True),
        # unmask position 0 so attention doesn't produce NaNs from 0/0 softmax
        all_masked_rows = key_padding_mask.all(dim=-1)
        if all_masked_rows.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_masked_rows, 0] = False

        encoded = self.transformer_encoder(x, src_key_padding_mask=key_padding_mask)  # [B, T, d_model]

        # 4. Masked Temporal Average Pooling
        # Formula: pooled = (encoded * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        summed = (encoded * mask_f).sum(dim=1)               # [B, d_model]
        count = mask_f.sum(dim=1).clamp_min(1.0)            # [B, 1]
        pooled = summed / count                              # [B, d_model]

        # 5. Classification Head
        pooled = self.head_norm(pooled)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)                     # [B, 4]

        return logits
