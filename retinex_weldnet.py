"""
Retinex-WeldNet: A Retinex-based low-light enhancement framework for weld images

This module implements the Retinex-WeldNet architecture as described in the LIDet-Net paper.
The framework consists of two core modules:
1. Illumination Estimator (IE): Models complex illumination distributions and adjusts global brightness
2. Visual Restoration Unit (VRU): Enhances detail representation and suppresses noise amplification

The VRU contains the Dynamic Fusion Model (DFM) which integrates:
- Illumination Guided Attention (IGA)
- Convolutional Block Attention Module (CBAM)
- Layer Normalization (LN)
- Feed-Forward Network (FFN)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import warnings
from torch.nn.init import _calculate_fan_in_and_fan_out

__all__ = ['RetinexWeldNet', 'IlluminationEstimator', 'VisualRestorationUnit']


def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)
    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


class GELU(nn.Module):
    def forward(self, x):
        return F.gelu(x)


class ChannelAttention(nn.Module):
    """Channel attention module for CBAM"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return x * self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """Spatial attention module for CBAM"""
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        return x * self.sigmoid(self.conv(concat))


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module
    Integrates channel and spatial attention for enhanced feature representation
    """
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class IlluminationGuidedAttention(nn.Module):
    """
    Illumination Guided Attention (IGA) module
    A lightweight alternative to IG-MSA that improves interpretability
    and enhances sensitivity to local details and illumination variations
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.query_conv = nn.Conv2d(dim, dim, 1, bias=False)
        self.key_conv = nn.Conv2d(dim, dim, 1, bias=False)
        self.value_conv = nn.Conv2d(dim, dim, 1, bias=False)
        self.illu_conv = nn.Conv2d(dim, dim, 1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
        
        self.pos_emb = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
        )

    def forward(self, x, illu_fea):
        b, c, h, w = x.shape
        
        query = self.query_conv(x).view(b, c, -1).permute(0, 2, 1)
        key = self.key_conv(x).view(b, c, -1)
        value = self.value_conv(x).view(b, c, -1)
        
        illu_weight = self.illu_conv(illu_fea).view(b, c, -1)
        value = value * torch.sigmoid(illu_weight)
        
        attention = self.softmax(torch.bmm(query, key) / (c ** 0.5))
        out = torch.bmm(value, attention.permute(0, 2, 1))
        out = out.view(b, c, h, w)
        
        pos_out = self.pos_emb(x)
        
        return self.gamma * out + x + pos_out


class LayerNorm2d(nn.Module):
    """Layer normalization for 2D feature maps"""
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)
        return x


class FeedForwardNetwork(nn.Module):
    """Feed-Forward Network with depth-wise convolution"""
    def __init__(self, dim, mult=4):
        super().__init__()
        hidden_dim = dim * mult
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, 1, 1, groups=hidden_dim, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, 1, bias=False),
        )

    def forward(self, x):
        return self.net(x)


class DynamicFusionModel(nn.Module):
    """
    Dynamic Fusion Model (DFM)
    Core component of the Visual Restoration Unit
    Integrates IGA, CBAM, LN, and FFN for adaptive feature refinement
    """
    def __init__(self, dim, num_blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList([])
        for _ in range(num_blocks):
            self.blocks.append(nn.ModuleList([
                LayerNorm2d(dim),
                IlluminationGuidedAttention(dim),
                CBAM(dim),
                LayerNorm2d(dim),
                FeedForwardNetwork(dim)
            ]))

    def forward(self, x, illu_fea):
        for ln1, iga, cbam, ln2, ffn in self.blocks:
            x = ln1(x)
            x = iga(x, illu_fea) + x
            x = cbam(x)
            x = ln2(x)
            x = ffn(x) + x
        return x


class IlluminationEstimator(nn.Module):
    """
    Illumination Estimator (IE)
    Models complex illumination distributions and dynamically adjusts global brightness
    
    According to the paper (Section 4.1):
    - First concatenates input image I with mean channel Lp
    - 1x1 convolution fuses the concatenated result
    - 5x5 depth-wise separable convolution extracts semantic cues
    - 1x1 convolution generates illumination map L
    
    Formula: Flu = IE(I, Lp)
    """
    def __init__(self, n_fea_middle, n_fea_in=4, n_fea_out=3):
        super().__init__()
        self.conv1 = nn.Conv2d(n_fea_in, n_fea_middle, kernel_size=1, bias=True)
        self.depth_conv = nn.Conv2d(
            n_fea_middle, n_fea_middle, kernel_size=5, padding=2, 
            bias=True, groups=n_fea_in
        )
        self.conv2 = nn.Conv2d(n_fea_middle, n_fea_out, kernel_size=1, bias=True)

    def forward(self, img):
        mean_c = img.mean(dim=1, keepdim=True)
        input_concat = torch.cat([img, mean_c], dim=1)
        
        x = self.conv1(input_concat)
        illu_fea = self.depth_conv(x)
        illu_map = self.conv2(illu_fea)
        
        return illu_fea, illu_map


class VisualRestorationUnit(nn.Module):
    """
    Visual Restoration Unit (VRU)
    Performs noise suppression and texture recovery on enhanced images
    
    Uses U-Net style encoder-decoder with DFM blocks
    """
    def __init__(self, in_dim=3, out_dim=3, dim=32, level=2, num_blocks=[2, 2, 2]):
        super().__init__()
        self.dim = dim
        self.level = level
        
        self.embedding = nn.Conv2d(in_dim, dim, 3, 1, 1, bias=False)
        
        self.encoder_layers = nn.ModuleList([])
        dim_level = dim
        for i in range(level):
            self.encoder_layers.append(nn.ModuleList([
                DynamicFusionModel(dim_level, num_blocks[i]),
                nn.Conv2d(dim_level, dim_level * 2, 4, 2, 1, bias=False),
                nn.Conv2d(dim_level, dim_level * 2, 4, 2, 1, bias=False)
            ]))
            dim_level *= 2
        
        self.bottleneck = DynamicFusionModel(dim_level, num_blocks[-1])
        
        self.decoder_layers = nn.ModuleList([])
        for i in range(level):
            self.decoder_layers.append(nn.ModuleList([
                nn.ConvTranspose2d(dim_level, dim_level // 2, 2, 2, 0),
                nn.Conv2d(dim_level, dim_level // 2, 1, 1, bias=False),
                DynamicFusionModel(dim_level // 2, num_blocks[level - 1 - i])
            ]))
            dim_level //= 2
        
        self.mapping = nn.Conv2d(dim, out_dim, 3, 1, 1, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, illu_fea):
        fea = self.embedding(x)
        
        fea_encoder = []
        illu_fea_list = []
        for dfm, fea_down, illu_down in self.encoder_layers:
            fea = dfm(fea, illu_fea)
            illu_fea_list.append(illu_fea)
            fea_encoder.append(fea)
            fea = fea_down(fea)
            illu_fea = illu_down(illu_fea)
        
        fea = self.bottleneck(fea, illu_fea)
        
        for i, (fea_up, fusion, dfm) in enumerate(self.decoder_layers):
            fea = fea_up(fea)
            fea = fusion(torch.cat([fea, fea_encoder[self.level - 1 - i]], dim=1))
            illu_fea = illu_fea_list[self.level - 1 - i]
            fea = dfm(fea, illu_fea)
        
        out = self.mapping(fea) + x
        return out


class RetinexWeldNetStage(nn.Module):
    """Single stage of Retinex-WeldNet"""
    def __init__(self, in_channels=3, out_channels=3, n_feat=32, level=2, num_blocks=[2, 2, 2]):
        super().__init__()
        self.ie = IlluminationEstimator(n_feat)
        self.vru = VisualRestorationUnit(
            in_dim=in_channels, out_dim=out_channels, 
            dim=n_feat, level=level, num_blocks=num_blocks
        )

    def forward(self, img):
        illu_fea, illu_map = self.ie(img)
        enhanced_img = img * illu_map + img
        output_img = self.vru(enhanced_img, illu_fea)
        return output_img


class RetinexWeldNet(nn.Module):
    """
    Retinex-WeldNet: Low-light enhancement framework for weld images
    
    Based on Retinex theory, this framework enhances low-light weld images through:
    1. Illumination-reflection decomposition
    2. Brightness adjustment and equalization
    3. Noise suppression and texture recovery
    
    Args:
        in_channels: Number of input channels (default: 3)
        out_channels: Number of output channels (default: 3)
        n_feat: Number of feature channels (default: 32)
        stage: Number of enhancement stages (default: 1)
        num_blocks: Number of DFM blocks at each level (default: [2, 2, 2])
    """
    def __init__(self, in_channels=3, out_channels=3, n_feat=32, stage=1, num_blocks=[2, 2, 2]):
        super().__init__()
        self.stage = stage
        self.stages = nn.Sequential(*[
            RetinexWeldNetStage(in_channels, out_channels, n_feat, level=2, num_blocks=num_blocks)
            for _ in range(stage)
        ])

    def forward(self, x):
        return self.stages(x)


if __name__ == '__main__':
    model = RetinexWeldNet(n_feat=32, stage=1, num_blocks=[2, 2, 2]).cuda()
    inputs = torch.randn((1, 3, 128, 128)).cuda()
    output = model(inputs)
    print(f"Input shape: {inputs.shape}")
    print(f"Output shape: {output.shape}")
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params / 1e6:.2f}M")
