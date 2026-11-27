"""Modern RF siniflandirma omurgalari ve yardimci ag bloklari."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# This class applies channel-wise Squeeze-and-Excitation attention to 1D feature maps.
class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    # This method computes channel gate weights from global average pooling and scales input.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=-1)
        w = self.fc(w).unsqueeze(-1)
        return x * w


# This class builds a 1D residual convolution block with SE attention.
class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, kernel_size: int = 5) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    # This method runs two 1D convolutions with a residual shortcut connection.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.shortcut(x))


# This class implements a multi-scale 1D SE-ResNet baseline model on raw I/Q.
class ResNet1D_SE(nn.Module):

    name = "ResNet1D_SE"
    input_type = "iq"

    def __init__(self, num_classes: int = 6) -> None:
        super().__init__()
        self.stem_s = nn.Conv1d(2, 24, kernel_size=3, stride=2, padding=1, bias=False)
        self.stem_m = nn.Conv1d(2, 24, kernel_size=9, stride=2, padding=4, bias=False)
        self.stem_l = nn.Conv1d(2, 16, kernel_size=17, stride=2, padding=8, bias=False)
        self.stem_bn = nn.BatchNorm1d(64)

        self.layer1 = ResBlock1D(64, 64, stride=2, kernel_size=5)
        self.layer2 = ResBlock1D(64, 128, stride=2, kernel_size=5)
        self.layer3 = ResBlock1D(128, 160, stride=2, kernel_size=5)
        self.layer4 = ResBlock1D(160, 192, stride=2, kernel_size=3)

        self.head = nn.Sequential(
            nn.LayerNorm(192 * 2),
            nn.Dropout(0.2),
            nn.Linear(192 * 2, num_classes),
        )

    # This method extracts mean+max pooled embeddings across the multi-scale stem and 4 residual stages.
    def extract_embedding(self, iq: torch.Tensor, spec: torch.Tensor | None = None) -> torch.Tensor:
        x = torch.cat([self.stem_s(iq), self.stem_m(iq), self.stem_l(iq)], dim=1)
        x = F.silu(self.stem_bn(x))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=-1)

    # This method maps the pooled ResNet embedding to class logits.
    def forward(self, iq: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_embedding(iq))


# This class builds a standard multi-head self-attention Transformer block for spectrogram patches.
class TransformerBlock(nn.Module):

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    # This method applies self-attention and a GELU MLP over patch tokens.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, c)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


# This class implements a tiny Vision Transformer baseline over 64x64 STFT spectrograms.
class SpectroViT_Tiny(nn.Module):

    name = "SpectroViT_Tiny"
    input_type = "spec"

    def __init__(
        self,
        num_classes: int = 6,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        patch_size: int = 8,
    ) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(2, embed_dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (64 // patch_size) * (64 // patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads=num_heads, mlp_ratio=2.5, dropout=0.1) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    # This method encodes spectrogram patches through Transformer blocks into a mean-pooled embedding.
    def extract_embedding(self, iq: torch.Tensor | None = None, spec: torch.Tensor | None = None) -> torch.Tensor:
        assert spec is not None
        x = self.patch_embed(spec)
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x.mean(dim=1)

    # This method passes the spectrogram embedding through the linear classification head.
    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_embedding(None, spec))


# This class implements the MCLDNN baseline combining I, Q, and joint I/Q streams with LSTM.
class MCLDNN(nn.Module):

    name = "MCLDNN"
    input_type = "iq"

    def __init__(self, num_classes: int = 6, lstm_hidden: int = 128) -> None:
        super().__init__()
        self.conv_iq = nn.Sequential(
            nn.Conv2d(1, 50, kernel_size=(2, 8), padding=(0, 3), bias=False),
            nn.BatchNorm2d(50),
            nn.ReLU(inplace=True),
        )
        self.conv_i = nn.Sequential(
            nn.Conv1d(1, 50, kernel_size=8, padding=3, bias=False),
            nn.BatchNorm1d(50),
            nn.ReLU(inplace=True),
        )
        self.conv_q = nn.Sequential(
            nn.Conv1d(1, 50, kernel_size=8, padding=3, bias=False),
            nn.BatchNorm1d(50),
            nn.ReLU(inplace=True),
        )
        self.conv_sep = nn.Sequential(
            nn.Conv2d(50, 50, kernel_size=(2, 8), padding=(0, 3), bias=False),
            nn.BatchNorm2d(50),
            nn.ReLU(inplace=True),
        )
        self.conv_comb = nn.Sequential(
            nn.Conv1d(100, 100, kernel_size=5, stride=4, padding=2, bias=False),
            nn.BatchNorm1d(100),
            nn.ReLU(inplace=True),
            nn.Conv1d(100, 100, kernel_size=5, stride=4, padding=2, bias=False),
            nn.BatchNorm1d(100),
            nn.ReLU(inplace=True),
        )
        self.lstm = nn.LSTM(
            input_size=100,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden, 128),
            nn.SELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    # This method runs multi-channel I/Q convolutions and returns the final LSTM hidden state.
    def extract_embedding(self, iq: torch.Tensor, spec: torch.Tensor | None = None) -> torch.Tensor:
        x_2d = self.conv_iq(iq.unsqueeze(1)).squeeze(2)
        fi = self.conv_i(iq[:, 0:1, :]).unsqueeze(2)
        fq = self.conv_q(iq[:, 1:2, :]).unsqueeze(2)
        f_sep = self.conv_sep(torch.cat([fi, fq], dim=2)).squeeze(2)
        t_min = min(x_2d.shape[-1], f_sep.shape[-1])
        x = torch.cat([x_2d[:, :, :t_min], f_sep[:, :, :t_min]], dim=1)
        x = self.conv_comb(x).transpose(1, 2)
        if x.is_cuda:
            with torch.backends.cudnn.flags(enabled=False):
                out, _ = self.lstm(x)
        else:
            out, _ = self.lstm(x)
        return out[:, -1, :]

    # This method computes class logits from the final LSTM hidden state.
    def forward(self, iq: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_embedding(iq))
