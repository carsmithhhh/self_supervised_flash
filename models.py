"""Shared model architecture for self-supervised pretraining and finetuning.

The backbone is :class:`ConformerModel`: a multi-scale conv tokenizer followed by the
from-scratch :class:`~conformer.ConformerEncoder` (no torchaudio). One backbone serves
several objectives via the ``mode`` argument to ``forward``:

    'masked_reco'      MAE: encode visible tokens, decode to reconstruct the waveform.
    'dino_pretraining' DINO: project token embeddings onto a prototype codebook.
    'just_embeddings'  return raw per-token encoder embeddings (probing, t-SNE, kNN).
    'finetuning'       per-bin classification + regression heads.

MAE is the preferred pretraining objective; DINO/contrastive are secondary.

Defaults are deep-and-narrow: ``d_model=144``, ``num_layers=12``, ``num_heads=6``.
Shapes use B=batch, L=waveform length, T=tokens (=L/token_size), D=d_model.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from conformer import ConformerEncoder
from masking import RandomSpanMasking


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding (non-trainable buffer).

    ``forward`` expects sequence-first input ``[T, B, D]``.
    """

    def __init__(self, d_model, max_len=16000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(0), :].unsqueeze(1).to(x.device)  # [T, 1, D]


class MultiLevelTokenizer(nn.Module):
    """Tokenize a waveform into ``window_len // token_size`` tokens.

    Parallel 1D convs (one per ``kernel_sizes`` entry) capture multi-scale temporal
    features; each branch is downsampled to the token rate, branches are concatenated,
    a 1x1 conv projects back to ``hidden_dim``, then a layer-norm. Output ``[B, hidden_dim, T]``.
    """

    def __init__(self, in_channels, hidden_dim, kernel_sizes=(20, 50, 100, 400), window_len=8000, token_size=10):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv1d(in_channels, hidden_dim, kernel_size=k, stride=1, padding=k // 2) for k in kernel_sizes]
        )
        # Lightweight 2-layer conv MLP that downsamples to the token rate
        # (depthwise stride-token_size + pointwise mixing keeps params small).
        self.downsample = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, stride=1, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=token_size, stride=token_size, padding=0, groups=hidden_dim, bias=False),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1, stride=1),
        )
        self.proj = nn.Conv1d(len(kernel_sizes) * hidden_dim, hidden_dim, kernel_size=1)

    def forward(self, x):
        conv_outs = [self.downsample(F.relu(conv(x))) for conv in self.convs]
        out = self.proj(torch.cat(conv_outs, dim=1))  # [B, hidden_dim, T]
        return F.layer_norm(out, out.shape[-2:])


class ConformerModel(nn.Module):
    """Multi-task Conformer backbone (see module docstring for the ``mode`` menu).

    Args:
        d_model: encoder width (default 144; must be divisible by ``num_heads``).
        num_heads / num_layers: conformer attention heads / blocks (default 6 / 12).
        token_size: waveform samples per token.
        window_len: waveform length in samples.
        ffn_factor / dropout / conv_kernel_size: conformer block settings.
        mae_masking_ratio: fraction of tokens masked for MAE (default 0.75).
        decoder_depth / d_decoder_factor / n_decoder_heads: MAE decoder settings
            (decoder width = ``d_model // d_decoder_factor``).
        dino_masking_ratio / num_prototypes / dino_proj_dim: DINO head settings
            (projection/codebook width ``dino_proj_dim`` is independent of ``d_model``).
    """

    def __init__(
        self,
        in_channels=1,
        d_model=144,
        num_heads=6,
        num_layers=12,
        token_size=10,
        window_len=8000,
        tokens="multi-level",
        kernel_sizes=(20, 50, 100, 400),
        ffn_factor=4,
        conv_kernel_size=21,
        dropout=0.2,
        mae_masking_ratio=0.75,
        decoder_depth=4,
        d_decoder_factor=1,
        n_decoder_heads=6,
        dino_masking_ratio=0.3,
        num_prototypes=1024,
        dino_proj_dim=256,
    ):
        super().__init__()
        self.d_model = d_model
        self.token_size = token_size
        self.window_len = window_len
        self.tokens = tokens
        self.mae_masking_ratio = mae_masking_ratio
        self.dino_masking_ratio = dino_masking_ratio
        self.num_prototypes = num_prototypes
        self.decoder_depth = decoder_depth
        self.d_decoder_factor = d_decoder_factor

        # --- Tokenizer + encoder ---
        if tokens == "multi-level":
            self.tokenizer = MultiLevelTokenizer(1, d_model, kernel_sizes, window_len, token_size)
        else:
            self.tokenizer = nn.Conv1d(1, d_model, kernel_size=token_size, stride=token_size)
        self.positional_encoding = PositionalEncoding(d_model, max_len=window_len)
        self.conformer = ConformerEncoder(
            embed_dim=d_model, num_heads=num_heads, num_layers=num_layers,
            conv_kernel_size=conv_kernel_size, ffn_factor=ffn_factor, dropout=dropout,
        )

        # --- MAE decoder (lightweight transformer over the full token sequence) ---
        d_dec = d_model // d_decoder_factor
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.enc_to_dec = nn.Linear(d_model, d_dec)
        self.positional_encoding_dec = PositionalEncoding(d_dec, max_len=window_len // token_size)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_dec, nhead=n_decoder_heads, dim_feedforward=d_dec * 4, dropout=dropout, batch_first=True
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=decoder_depth)
        self.decoder_norm = nn.LayerNorm(d_dec)
        self.reco_out = nn.Linear(d_dec, token_size)

        # --- DINO projection head + prototype codebook ---
        self.dino_mlp = nn.Sequential(
            nn.Linear(d_model, 512), nn.GELU(),
            nn.Linear(512, 512), nn.GELU(),
            nn.Linear(512, dino_proj_dim, bias=False),
        )
        self.dino_last = nn.Linear(dino_proj_dim, dino_proj_dim, bias=False)
        self.prototypes = nn.Parameter(torch.rand(dino_proj_dim, num_prototypes))

        # --- Finetuning heads (per-bin classification + regression) ---
        self.upsample = nn.Linear(d_model, d_model)
        self.class_l1 = nn.Conv1d(d_model, d_model // 2, 1)
        self.class_l2 = nn.Conv1d(d_model // 2, 1, 1)
        self.reg_l1 = nn.Conv1d(d_model, d_model // 2, 1)
        self.reg_l2 = nn.Conv1d(d_model // 2, 1, 1)

    def _encode(self, x_tokens):
        """``[B, D, T]`` token features -> ``[B, T, D]`` encoder embeddings (with pos-enc)."""
        x = x_tokens.permute(2, 0, 1)          # [T, B, D]
        x = self.positional_encoding(x)
        x = x.permute(1, 0, 2)                 # [B, T, D]
        return self.conformer(x)

    def _dino_logits(self, x):
        """Project encoder embeddings onto the (normalized) prototype codebook."""
        x = self.dino_mlp(x)
        x = F.normalize(x, dim=-1)
        x = F.linear(x, F.normalize(self.dino_last.weight, dim=1))
        return x @ F.normalize(self.prototypes, dim=0)  # [B, T, num_prototypes]

    def forward(self, data, mode="masked_reco", masking="mask"):
        x_tokens = self.tokenizer(data)        # [B, D, T]
        B, _, _ = data.shape
        L_tokens = x_tokens.size(-1)

        if mode == "masked_reco":
            return self._encode_for_mae(x_tokens, data, B, L_tokens)  # (x_recon, target, mask)

        if mode == "dino_pretraining":
            if masking == "mask":
                # Span-mask token features (zeroed) before encoding.
                _, x_tokens = RandomSpanMasking(self.dino_masking_ratio, mean_span=5, mode="dino")(x_tokens)
            return self._dino_logits(self._encode(x_tokens))

        if mode == "just_embeddings":
            return self._encode(x_tokens)      # [B, T, D]

        if mode == "finetuning":
            x = self.upsample(x_tokens.permute(0, 2, 1))   # [B, T, D] (tokens still [B,D,T] -> [B,T,D])
            x = x.permute(0, 2, 1)                          # [B, D, T]
            x = F.interpolate(x, size=self.window_len, mode="linear", align_corners=False)
            class_logits = self.class_l2(F.relu(self.class_l1(x)))
            reg_logits = self.reg_l2(F.relu(self.reg_l1(x)))
            return class_logits, reg_logits

        raise ValueError(f"Invalid mode {mode!r}. Expected masked_reco / dino_pretraining / just_embeddings / finetuning.")

    def _encode_for_mae(self, x_tokens, target, B, L_tokens):
        """MAE path: mask tokens, encode only visible ones, decode to a waveform.

        Returns ``(x_recon [B, 1, L], target [B, 1, L], mask [B, T])``. ``target`` is the
        waveform passed to ``forward`` (already transformed/normalized by the caller).
        """
        x = x_tokens.permute(2, 0, 1)
        x = self.positional_encoding(x)
        x = x.permute(1, 0, 2)                 # [B, T, D]

        masker = RandomSpanMasking(self.mae_masking_ratio, mean_span=5, mode="masked_reco")
        mask = masker.mask_tokens(B, L_tokens, device=x.device)   # [B, T], 1 = masked

        # Exact-count masking => every sample has the same visible length (no padding).
        x_visible, visible_idx, vis_lengths = tokens_to_visible(x, mask)
        x_encoded = self.conformer(x_visible)                     # [B, T_vis, D]
        x_full = tokens_to_full(x_encoded, mask, self.mask_token, visible_idx, vis_lengths)

        x_dec = self.enc_to_dec(x_full).permute(1, 0, 2)          # [T, B, d_dec]
        x_dec = self.positional_encoding_dec(x_dec).permute(1, 0, 2)
        x_dec = self.decoder_norm(self.decoder(x_dec))
        x_recon_tokens = self.reco_out(x_dec)                     # [B, T, token_size]

        B_, T, ts = x_recon_tokens.shape
        x_recon = x_recon_tokens.reshape(B_, 1, T * ts)           # [B, 1, L]
        return x_recon, target, mask


class DetectionHead(nn.Module):
    """Per-bin flash-classification head on token embeddings ``[B, T, D]`` -> ``[B, 1, L]``."""

    def __init__(self, d_model=144, window_len=8000):
        super().__init__()
        self.window_len = window_len
        self.upsample = nn.Linear(d_model, d_model)
        self.class_l1 = nn.Conv1d(d_model, d_model // 2, 1)
        self.class_l2 = nn.Conv1d(d_model // 2, 1, 1)

    def forward(self, x):
        x = self.upsample(x).permute(0, 2, 1)
        x = F.interpolate(x, size=self.window_len, mode="linear", align_corners=False)
        return self.class_l2(F.relu(self.class_l1(x)))


class RegressionHead(nn.Module):
    """Per-bin photon-count head on token embeddings ``[B, T, D]`` -> ``[B, 1, L]``."""

    def __init__(self, d_model=144, window_len=8000):
        super().__init__()
        self.window_len = window_len
        self.upsample = nn.Linear(d_model, d_model)
        self.reg_l1 = nn.Conv1d(d_model, d_model // 2, 1)
        self.reg_l2 = nn.Conv1d(d_model // 2, 1, 1)

    def forward(self, x):
        x = self.upsample(x).permute(0, 2, 1)
        x = F.interpolate(x, size=self.window_len, mode="linear", align_corners=False)
        return self.reg_l2(F.relu(self.reg_l1(x)))


class HybridHead(nn.Module):
    """Joint detection + regression head with temporal context and learnable upsampling.

    Input ``[B, T, D]`` -> ``(class_logits, reg_logits)`` each ``[B, 1, T * token_size]``.
    """

    def __init__(self, d_model=144, num_context_layers=2, dropout=0.1, token_size=10):
        super().__init__()
        self.context_layers = nn.ModuleList(
            [nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model) for _ in range(num_context_layers)]
        )
        self.context_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_context_layers)])
        self.pre_upsample_proj = nn.Linear(d_model, d_model)
        self.upsample = nn.ConvTranspose1d(d_model, d_model, kernel_size=token_size, stride=token_size, padding=0)
        self.post_upsample_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.post_upsample_norm = nn.LayerNorm(d_model)
        self.class_head = nn.Sequential(
            nn.Conv1d(d_model, d_model // 2, 3, padding=1), nn.GroupNorm(8, d_model // 2), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Conv1d(d_model // 2, d_model // 4, 3, padding=1), nn.GroupNorm(4, d_model // 4), nn.ReLU(inplace=True),
            nn.Conv1d(d_model // 4, 1, 1),
        )
        self.reg_head = nn.Sequential(
            nn.Conv1d(d_model, d_model // 2, 3, padding=1), nn.GroupNorm(8, d_model // 2), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Conv1d(d_model // 2, d_model // 4, 3, padding=1), nn.GroupNorm(4, d_model // 4), nn.ReLU(inplace=True),
            nn.Conv1d(d_model // 4, 1, 1), nn.Softplus(),
        )
        nn.init.xavier_uniform_(self.upsample.weight)
        if self.upsample.bias is not None:
            nn.init.zeros_(self.upsample.bias)

    def forward(self, x):
        x_ctx = x.permute(0, 2, 1)                         # [B, D, T]
        for conv, norm in zip(self.context_layers, self.context_norms):
            residual = x_ctx
            x_ctx = conv(x_ctx).permute(0, 2, 1)
            x_ctx = F.gelu(norm(x_ctx)).permute(0, 2, 1)
            x_ctx = x_ctx + residual
        x_ctx = self.pre_upsample_proj(x_ctx.permute(0, 2, 1)).permute(0, 2, 1)
        x_up = self.post_upsample_conv(self.upsample(x_ctx))
        x_up = F.gelu(self.post_upsample_norm(x_up.permute(0, 2, 1))).permute(0, 2, 1)
        return self.class_head(x_up), self.reg_head(x_up)


# --- Token <-> visible-token helpers for MAE ---
def tokens_to_visible(x, mask):
    """Gather visible (unmasked) tokens.

    Args:
        x: ``[B, T, D]`` token embeddings.
        mask: ``[B, T]`` with 1 = masked, 0 = visible.
    Returns ``(x_visible [B, T_vis_max, D], visible_idx (list of index tensors), vis_lengths [B])``.
    With exact-count masking ``T_vis`` is identical across the batch (no padding).
    """
    B, T, D = x.shape
    visible_idx = [(mask[b] == 0).nonzero(as_tuple=True)[0] for b in range(B)]
    vis_lengths = torch.tensor([idx.size(0) for idx in visible_idx], device=x.device)
    L_vis_max = int(vis_lengths.max().item())
    x_visible = torch.zeros(B, L_vis_max, D, device=x.device, dtype=x.dtype)
    for b in range(B):
        x_visible[b, : vis_lengths[b]] = x[b, visible_idx[b]]
    return x_visible, visible_idx, vis_lengths


def tokens_to_full(x_encoded, mask, mask_token, visible_idx, vis_lengths):
    """Scatter encoded visible tokens back into a full sequence, filling masked slots
    with the shared learnable ``mask_token``. Returns ``[B, T, D]``."""
    B, T = mask.shape
    D = x_encoded.size(-1)
    x_full = mask_token.expand(B, T, D).clone()
    for b in range(B):
        x_full[b, visible_idx[b]] = x_encoded[b, : vis_lengths[b]]
    return x_full
