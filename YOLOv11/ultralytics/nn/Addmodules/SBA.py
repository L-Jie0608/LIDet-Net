"""
Selective Boundary Aggregation (SBA) Module for RE-YOLO

Core component of the Re-Calibrated Feature Pyramid Network (RC-FPN).
Adaptively fuses multi-scale features with emphasis on boundary cues
for improved defect localization in weld inspection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['SBA', 'RAU', 'C3k2_SBA']


class RAU(nn.Module):
    """
    Re-calibration Attention Unit
    
    Performs feature selection and fusion through pointwise weighted sum
    and inverse calibration operation.
    """
    def __init__(self, channels):
        super().__init__()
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
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(channels)
        )

    def forward(self, fs, fb):
        ws = self.weight_s(fs)
        wb = self.weight_b(fb)
        weighted = ws * fb + wb * fs
        inverse = self.inverse_calibration(fs)
        return weighted + inverse + fs


class SBA(nn.Module):
    """
    Selective Boundary Aggregation Module
    
    Fuses features from different scales with emphasis on boundary information.
    Takes a list of feature tensors and outputs fused features.
    
    Formula: Z = C3x3(Concat(PAU(Fs,Fb), PAU(Fb,Fs)))
    """
    def __init__(self, c1, c2=None):
        super().__init__()
        if c2 is None:
            c2 = c1
        c = c1 if c1 <= c2 else c2
        
        self.align1 = nn.Conv2d(c1, c, 1, bias=False) if c1 != c else nn.Identity()
        self.align2 = nn.Conv2d(c2, c, 1, bias=False) if c2 != c else nn.Identity()
        
        self.rau1 = RAU(c)
        self.rau2 = RAU(c)
        self.fusion = nn.Sequential(
            nn.Conv2d(c * 2, c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            if len(x) == 2:
                f1, f2 = x
            else:
                f1 = x[0]
                f2 = x[-1]
        else:
            return x
        
        if f1.shape[2:] != f2.shape[2:]:
            f2 = F.interpolate(f2, size=f1.shape[2:], mode='bilinear', align_corners=False)
        
        f1 = self.align1(f1)
        f2 = self.align2(f2)
        
        out1 = self.rau1(f1, f2)
        out2 = self.rau2(f2, f1)
        concat = torch.cat([out1, out2], dim=1)
        return self.fusion(concat)


class SBA_Fusion(nn.Module):
    """
    SBA-based feature fusion for RC-FPN
    Replaces standard concatenation in YOLOv11 neck
    """
    def __init__(self, c1, c2):
        super().__init__()
        self.c1 = c1
        self.c2 = c2
        c = c1
        
        self.align1 = nn.Conv2d(c1, c, 1, bias=False) if c1 != c else nn.Identity()
        self.align2 = nn.Conv2d(c2, c, 1, bias=False) if c2 != c else nn.Identity()
        
        self.rau1 = RAU(c)
        self.rau2 = RAU(c)
        
        self.fusion = nn.Sequential(
            nn.Conv2d(c * 2, c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            f1, f2 = x[0], x[1]
        else:
            return x
        
        if f1.shape[2:] != f2.shape[2:]:
            f2 = F.interpolate(f2, size=f1.shape[2:], mode='bilinear', align_corners=False)
        
        f1 = self.align1(f1)
        f2 = self.align2(f2)
        
        out1 = self.rau1(f1, f2)
        out2 = self.rau2(f2, f1)
        
        return self.fusion(torch.cat([out1, out2], dim=1))


class Bottleneck_SBA(nn.Module):
    """Bottleneck with SBA attention"""
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = nn.Sequential(
            nn.Conv2d(c1, c_, k[0], 1, k[0]//2, bias=False),
            nn.BatchNorm2d(c_),
            nn.SiLU(inplace=True)
        )
        self.cv2 = nn.Sequential(
            nn.Conv2d(c_, c2, k[1], 1, k[1]//2, groups=g, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True)
        )
        self.sba = SBA(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        y = self.sba([y, x]) if self.add else y
        return x + y if self.add else y


class C3k2_SBA(nn.Module):
    """C3k2 module with SBA-enhanced bottleneck for RC-FPN"""
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, k=3):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = nn.Sequential(
            nn.Conv2d(c1, 2 * self.c, 1, 1, bias=False),
            nn.BatchNorm2d(2 * self.c),
            nn.SiLU(inplace=True)
        )
        self.cv2 = nn.Sequential(
            nn.Conv2d((2 + n) * self.c, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True)
        )
        self.m = nn.ModuleList(
            Bottleneck_SBA(self.c, self.c, shortcut, g, k=(k, k), e=1.0) 
            for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


if __name__ == '__main__':
    f1 = torch.randn(1, 256, 80, 80)
    f2 = torch.randn(1, 256, 40, 40)
    
    sba = SBA(256)
    out = sba([f1, f2])
    print(f"SBA output: {out.shape}")
    
    x = torch.randn(1, 256, 80, 80)
    c3k2_sba = C3k2_SBA(256, 256, n=2)
    out = c3k2_sba(x)
    print(f"C3k2_SBA output: {out.shape}")
