"""EPIC-Inv, Zhang et al., AEI 2026. Axes are always B,C,T,X,Y."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    widths: tuple = (6, 12, 24, 48)
    topology: str = "figure1"
    antenna_kernel: int = 3
    ffn_ratio: int = 2
    dropout: float = 0.0

    def __post_init__(self):
        if len(self.widths) != 4 or any(type(c) is not int or c < 1 for c in self.widths):
            raise ValueError("widths must contain four positive integers")
        if self.widths[-1] * 3 % 4:
            raise ValueError("3*C4 must be divisible by four attention heads")
        if self.topology not in {"figure1", "section3.3"}:
            raise ValueError("topology must be figure1 or section3.3")
        if self.antenna_kernel < 1 or self.antenna_kernel % 2 != 1:
            raise ValueError("antenna_kernel must be positive and odd")
        if self.ffn_ratio < 1 or not 0 <= self.dropout < 1:
            raise ValueError("invalid feed-forward expansion or dropout")


def coordinates(field):
    axes = [torch.linspace(-1, 1, n, device=field.device, dtype=field.dtype)
            if n > 1 else field.new_zeros(1) for n in field.shape[-3:]]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=0)
    return grid.unsqueeze(0).expand(field.shape[0], -1, -1, -1, -1)


class AntennaAttention(nn.Module):
    def __init__(self, kernel):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel, padding=kernel // 2, bias=False)

    def forward(self, features):
        descriptor = features.mean(dim=(1, 2, 3)).unsqueeze(1)
        weights = self.conv(descriptor).sigmoid()
        return features * weights[:, :, None, None, :]


class CAEBlock(nn.Module):
    def __init__(self, in_channels, width, antenna_kernel):
        super().__init__()
        self.coord = nn.Conv3d(in_channels + 3, width, 3, padding=1)
        self.directional = nn.Sequential(
            nn.Conv3d(width, width, (3, 1, 1), padding=(1, 0, 0), groups=width),
            nn.Conv3d(width, width, (1, 3, 1), padding=(0, 1, 0), groups=width),
            nn.Conv3d(width, width, (1, 1, 3), padding=(0, 0, 1), groups=width),
            nn.Conv3d(width, width, 1),
        )
        self.antenna = AntennaAttention(antenna_kernel)
        self.residual = nn.Sequential(
            nn.Conv3d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm3d(width), nn.ReLU(),
            nn.Conv3d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm3d(width), nn.ReLU(),
        )

    def forward(self, x):
        shallow = self.coord(torch.cat((x, coordinates(x)), dim=1))
        antenna = self.antenna(self.directional(shallow))
        fused = F.relu(antenna + self.residual(antenna))
        return torch.cat((shallow, antenna, fused), dim=1)


class DecoderStage(nn.Module):
    def __init__(self, in_channels, width, antenna_kernel):
        super().__init__()
        skip_channels, up_channels = 3 * width, 4 * width
        self.up = nn.ConvTranspose3d(in_channels, up_channels, 2, stride=2)
        self.skip_proj = nn.Sequential(nn.Conv3d(skip_channels, width, 1, bias=False),
                                       nn.BatchNorm3d(width))
        self.up_proj = nn.Sequential(nn.Conv3d(up_channels, width, 1, bias=False),
                                     nn.BatchNorm3d(width))
        self.score = nn.Conv3d(width, 1, 1)
        self.fusion = CAEBlock(up_channels + skip_channels, width, antenna_kernel)

    def forward(self, x, skip):
        # Output padding matches the saved encoder grid even when an axis is odd.
        up = self.up(x, output_size=skip.shape[-3:])
        weights = self.score(F.relu(self.skip_proj(skip) + self.up_proj(up))).sigmoid()
        return self.fusion(torch.cat((up, skip * weights), dim=1))


class EPICInv(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config
        self.encoders = nn.ModuleList()
        channels = 1
        for width in cfg.widths:
            self.encoders.append(CAEBlock(channels, width, cfg.antenna_kernel))
            channels = 3 * width
        self.pool = nn.MaxPool3d(2, stride=2)
        # Independent weights per encoder layer, no positional encoding.
        self.bridge = nn.Sequential(*[
            nn.TransformerEncoderLayer(channels, 4, channels * cfg.ffn_ratio,
                                       dropout=cfg.dropout, activation="relu",
                                       batch_first=True, norm_first=True)
            for _ in range(2)
        ])
        self.decoders = nn.ModuleList()
        decoder_widths = cfg.widths if cfg.topology == "figure1" else cfg.widths[:-1]
        for width in reversed(decoder_widths):
            self.decoders.append(DecoderStage(channels, width, cfg.antenna_kernel))
            channels = 3 * width
        self.head = nn.Conv3d(channels, 1, 1)
        # A positive starting bias keeps Eq. (27) away from its initial singularity.
        nn.init.constant_(self.head.bias, 5.0)

    def forward(self, field):
        if field.ndim != 5 or field.size(1) != 1 or not field.is_floating_point():
            raise ValueError("expected a floating field [B,1,T,X,Y]")
        if min(field.shape[-3:]) < 2 ** len(self.decoders):
            raise ValueError(f"each spatial dimension must be >= {2 ** len(self.decoders)}")
        x = field
        skips = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            if i < len(self.decoders):
                skips.append(x)
                x = self.pool(x)
        shape = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        x = self.bridge(tokens).transpose(1, 2).reshape(shape)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip)
        epsilon = self.head(x)
        return F.interpolate(epsilon, size=field.shape[-3:], mode="trilinear", align_corners=False)
