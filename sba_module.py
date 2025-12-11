"""
Selective Boundary Aggregation (SBA) Module for RE-YOLO

This module implements the SBA mechanism as described in the LIDet-Net paper.
SBA is the core component of the Re-Calibrated Feature Pyramid Network (RC-FPN),
designed to adaptively fuse multi-scale features with emphasis on boundary cues.

Key features:
1. Linear transformation for feature alignment (Ws, Wb)
2. Re-calibration Attention Unit (RAU) for feature selection and fusion
3. Pointwise weighted sum and inverse calibration operation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['SBA', 'RAU', 'RCFPN']


class RAU(nn.Module):
    """
    Re-calibration Attention Unit (RAU)
    
    Performs feature selection and fusion through:
    1. Pointwise weighted sum to capture complementary information
    2. Inverse calibration to rectify boundary representation deficiencies
    
    Formula: PAU(Fs, Fb) = sigma(Fs) * Fb + T^(-1)(Fs) * Fb + Fs
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.weight_s = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )
        self.weight_b = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )
        self.inverse_calibration = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels)
        )

    def forward(self, fs, fb):
        weight_s = self.weight_s(fs)
        weight_b = self.weight_b(fb)
        weighted_sum = weight_s * fb + weight_b * fs
        inverse_calib = self.inverse_calibration(fs)
        out = weighted_sum + inverse_calib + fs
        return out


class SBA(nn.Module):
    """
    Selective Boundary Aggregation (SBA) Module
    
    Adaptively fuses shallow features (T1) and deep features (T2) with
    emphasis on boundary information for improved defect localization.
    
    Process:
    1. Map features to unified channel dimension via Ws and Wb
    2. Process with RAU for feature selection and fusion
    3. Concatenate, batch normalize, and apply 3x3 conv with ReLU
    
    Formula: Z = C3x3(Concat(PAU(Fs,Fb), PAU(Fb,Fs)))
    
    Args:
        in_channels_shallow: Channels of shallow feature map
        in_channels_deep: Channels of deep feature map  
        out_channels: Output channels after fusion
    """
    def __init__(self, in_channels_shallow, in_channels_deep, out_channels):
        super().__init__()
        
        self.ws = nn.Sequential(
            nn.Conv2d(in_channels_shallow, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
        self.wb = nn.Sequential(
            nn.Conv2d(in_channels_deep, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        
        self.rau_sb = RAU(out_channels)
        self.rau_bs = RAU(out_channels)
        
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, shallow_feat, deep_feat):
        if shallow_feat.shape[2:] != deep_feat.shape[2:]:
            deep_feat = F.interpolate(
                deep_feat, size=shallow_feat.shape[2:], 
                mode='bilinear', align_corners=False
            )
        
        fs = self.ws(shallow_feat)
        fb = self.wb(deep_feat)
        
        out_sb = self.rau_sb(fs, fb)
        out_bs = self.rau_bs(fb, fs)
        
        concat = torch.cat([out_sb, out_bs], dim=1)
        out = self.fusion(concat)
        
        return out


class SBAv2(nn.Module):
    """
    Simplified SBA module for YOLO integration
    Takes a list of features and performs selective boundary aggregation
    """
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.num_inputs = len(in_channels_list)
        
        self.channel_align = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels)
            ) for c in in_channels_list
        ])
        
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.Sigmoid()
        )
        
        self.weights = nn.Parameter(torch.ones(self.num_inputs))
        self.eps = 1e-4
        
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, features):
        target_size = features[0].shape[2:]
        
        aligned_features = []
        for i, feat in enumerate(features):
            if feat.shape[2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            aligned_features.append(self.channel_align[i](feat))
        
        weights = F.softmax(self.weights, dim=0)
        fused = sum(w * f for w, f in zip(weights, aligned_features))
        
        avg_out = torch.mean(fused, dim=1, keepdim=True)
        max_out, _ = torch.max(fused, dim=1, keepdim=True)
        spatial_weight = self.spatial_attn(torch.cat([avg_out, max_out], dim=1))
        fused = fused * spatial_weight
        
        out = self.fusion(fused)
        return out


class RCFPN(nn.Module):
    """
    Re-Calibrated Feature Pyramid Network (RC-FPN)
    
    Replaces standard FPN with SBA-based feature fusion for improved
    boundary sensitivity and multi-scale feature integration.
    
    Args:
        in_channels: List of input channels for each level [P2, P3, P4, P5]
        out_channels: Output channels for all levels
    """
    def __init__(self, in_channels=[64, 128, 256, 512], out_channels=256):
        super().__init__()
        
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1) for c in in_channels
        ])
        
        self.sba_p5_p4 = SBA(out_channels, out_channels, out_channels)
        self.sba_p4_p3 = SBA(out_channels, out_channels, out_channels)
        self.sba_p3_p2 = SBA(out_channels, out_channels, out_channels)
        
        self.sba_p2_p3 = SBA(out_channels, out_channels, out_channels)
        self.sba_p3_p4 = SBA(out_channels, out_channels, out_channels)
        self.sba_p4_p5 = SBA(out_channels, out_channels, out_channels)

    def forward(self, features):
        p2, p3, p4, p5 = features
        
        p2 = self.lateral_convs[0](p2)
        p3 = self.lateral_convs[1](p3)
        p4 = self.lateral_convs[2](p4)
        p5 = self.lateral_convs[3](p5)
        
        p4 = self.sba_p5_p4(p4, p5)
        p3 = self.sba_p4_p3(p3, p4)
        p2 = self.sba_p3_p2(p2, p3)
        
        p3 = self.sba_p2_p3(p3, p2)
        p4 = self.sba_p3_p4(p4, p3)
        p5 = self.sba_p4_p5(p5, p4)
        
        return [p2, p3, p4, p5]


if __name__ == '__main__':
    shallow = torch.randn(1, 64, 64, 64)
    deep = torch.randn(1, 128, 32, 32)
    
    sba = SBA(64, 128, 64)
    out = sba(shallow, deep)
    print(f"SBA output shape: {out.shape}")
    
    features = [
        torch.randn(1, 64, 160, 160),
        torch.randn(1, 128, 80, 80),
        torch.randn(1, 256, 40, 40),
        torch.randn(1, 512, 20, 20)
    ]
    
    rcfpn = RCFPN([64, 128, 256, 512], 256)
    outputs = rcfpn(features)
    for i, out in enumerate(outputs):
        print(f"RC-FPN P{i+2} output shape: {out.shape}")
