"""
app/cmose_model.py
Experiment 6B — True Cross-Attention + Gated Multimodal Fusion
Exact architecture as trained. Frozen deployment copy.
SHA256: 57d49558fbb1945e4f23bd2154a981e7dee1469c5108c349f6e683b0e4e8cab3
"""
from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# ── Frozen constants ─────────────────────────────────────────────────────────
CHECKPOINT_SHA256 = "57d49558fbb1945e4f23bd2154a981e7dee1469c5108c349f6e683b0e4e8cab3"
CHECKPOINT_SIZE_BYTES = 10383258
EXPERIMENT = "6B"
VAL_MACRO_F1 = 0.661098569338732
TEST_MACRO_F1 = 0.6439
TEST_ACCURACY = 0.7498

# ── Class mapping ────────────────────────────────────────────────────────────
CLASS_NAMES = ["Highly Disengage", "Disengage", "Engage", "Highly Engage"]
CLASS_IDS = {name: i for i, name in enumerate(CLASS_NAMES)}
GATE_NAMES = ["visual", "i3d", "bert", "audio", "crossmodal"]

# ── Architecture ─────────────────────────────────────────────────────────────

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class OpenFaceTemporalEncoderWithPooling(nn.Module):
    """(B, T=64, 43) -> (B, 8, hidden_dim)"""

    def __init__(
        self,
        in_features: int = 43,
        hidden_dim: int = 128,
        num_pooled_tokens: int = 8,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_enc = PositionalEncoding(hidden_dim, max_len=128)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool_queries = nn.Parameter(
            torch.randn(1, num_pooled_tokens, hidden_dim) * 0.02
        )
        self.pool_mha = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=nhead, batch_first=True, dropout=dropout
        )
        self.pool_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.proj(x)
        h = self.pos_enc(h)
        key_padding_mask = ~mask  # True = ignore (padding)
        # Real-time safety guard: If all frames are masked out (e.g. no face frames received yet),
        # unmask the first token so PyTorch's nested tensor encoder does not raise a zero-numel error.
        all_padded = key_padding_mask.all(dim=-1)
        if all_padded.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_padded, 0] = False

        seq_out = self.transformer(h, src_key_padding_mask=key_padding_mask)
        queries = self.pool_queries.expand(B, -1, -1)
        attn_pool_out, _ = self.pool_mha(
            query=queries, key=seq_out, value=seq_out,
            key_padding_mask=key_padding_mask,
        )
        return self.pool_norm(queries + attn_pool_out)


class CrossAttentionGatedModel(nn.Module):
    """
    Experiment 6B multimodal model.
    Inputs:
        of_frames:  (B, 64, 43)  normalized OpenFace
        of_mask:    (B, 64)      bool, True=real frame
        i3d:        (B, 1024)    normalized I3D
        bert:       (B, 768)     normalized BERT
        acoustics:  (B, 6)       normalized acoustics
    Outputs (return_gates=False):
        logits: (B, 4)
    Outputs (return_gates=True):
        logits: (B, 4), gate_weights: (B, 5)
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.of_encoder = OpenFaceTemporalEncoderWithPooling(
            in_features=43, hidden_dim=hidden_dim, num_pooled_tokens=8,
            nhead=nhead, num_layers=num_layers, dropout=dropout,
        )
        self.i3d_proj = nn.Sequential(
            nn.Linear(1024, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.bert_proj = nn.Sequential(
            nn.Linear(768, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.acoustics_proj = nn.Sequential(
            nn.Linear(6, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.cross_attn1 = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=nhead, batch_first=True, dropout=dropout,
        )
        self.norm1_attn = nn.LayerNorm(hidden_dim)
        self.ffn1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.Dropout(dropout),
        )
        self.norm1_ffn = nn.LayerNorm(hidden_dim)

        self.global_query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.cross_attn2 = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=nhead, batch_first=True, dropout=dropout,
        )
        self.norm2_attn = nn.LayerNorm(hidden_dim)
        self.ffn2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.Dropout(dropout),
        )
        self.norm2_ffn = nn.LayerNorm(hidden_dim)

        self.gate_proj = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, of_frames, of_mask, i3d, bert, acoustics, return_gates=False):
        B = of_frames.size(0)
        of_tokens = self.of_encoder(of_frames, of_mask)
        r_visual = of_tokens.mean(dim=1)
        r_i3d = self.i3d_proj(i3d)
        r_bert = self.bert_proj(bert)
        r_audio = self.acoustics_proj(acoustics)

        context = torch.stack([r_i3d, r_bert, r_audio], dim=1)
        attn1_out, _ = self.cross_attn1(query=of_tokens, key=context, value=context)
        of_cross = self.norm1_attn(of_tokens + attn1_out)
        of_cross = self.norm1_ffn(of_cross + self.ffn1(of_cross))

        g_query = self.global_query.expand(B, -1, -1)
        attn2_out, _ = self.cross_attn2(query=g_query, key=of_cross, value=of_cross)
        cm_out = self.norm2_attn(g_query + attn2_out)
        cm_out = self.norm2_ffn(cm_out + self.ffn2(cm_out))
        r_crossmodal = cm_out.squeeze(1)

        modality_stack = torch.stack([r_visual, r_i3d, r_bert, r_audio, r_crossmodal], dim=1)
        gate_logits = self.gate_proj(modality_stack).squeeze(-1)
        gate_weights = torch.softmax(gate_logits, dim=-1)
        fused = torch.sum(gate_weights.unsqueeze(-1) * modality_stack, dim=1)
        logits = self.classifier(fused)

        if return_gates:
            return logits, gate_weights
        return logits


def load_cmose_model(
    checkpoint_path: str,
    device: torch.device,
    verify_sha256: bool = True,
) -> Tuple["CrossAttentionGatedModel", Dict[str, Any]]:
    """Load Exp6B checkpoint, verify SHA256, return (model, metadata)."""
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Exp6B checkpoint not found: {path}")

    if verify_sha256:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != CHECKPOINT_SHA256:
            raise RuntimeError(
                f"Checkpoint SHA256 MISMATCH!\n"
                f"  Expected: {CHECKPOINT_SHA256}\n"
                f"  Got:      {sha}"
            )
        logger.info("Exp6B checkpoint SHA256 verified: OK")

    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    state_dict = ckpt.get("model_state_dict") if isinstance(ckpt, dict) else ckpt

    model = CrossAttentionGatedModel(
        hidden_dim=128, nhead=4, num_layers=2, num_classes=4, dropout=0.15,
    )
    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    if missing:
        raise RuntimeError(f"Missing keys: {missing}")
    if unexpected:
        logger.warning("Unexpected keys (ignored): %s", unexpected)

    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    metadata = {
        "experiment": EXPERIMENT,
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "val_macro_f1": float(ckpt.get("val_macro_f1", VAL_MACRO_F1)) if isinstance(ckpt, dict) else VAL_MACRO_F1,
        "test_macro_f1": TEST_MACRO_F1,
        "test_accuracy": TEST_ACCURACY,
        "sha256": CHECKPOINT_SHA256,
        "device": str(device),
        "num_parameters": sum(p.numel() for p in model.parameters()),
    }
    logger.info(
        "Exp6B loaded: %d params, epoch=%s, val_macro_f1=%.4f",
        metadata["num_parameters"], metadata["epoch"], metadata["val_macro_f1"],
    )
    return model, metadata
