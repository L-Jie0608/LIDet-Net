"""
LIDet-Net: Low-light Illumination and Defect Detection Network

An end-to-end framework for weld defect detection in low-light industrial environments.
The framework combines dynamic illumination enhancement with multi-scale object detection.

Key Components:
1. Dynamic branching mechanism based on luminance threshold
2. Retinex-WeldNet for low-light image enhancement
3. RE-YOLO for multi-scale defect detection

Usage:
    model = LIDetNet()
    enhanced_img, detections = model(low_light_image)
"""

import torch
import torch.nn as nn
import numpy as np
from retinex_weldnet import RetinexWeldNet

__all__ = ['LIDetNet', 'compute_luminance', 'LuminanceEvaluator']


def compute_luminance(image):
    """
    Compute average luminance of an image
    
    Args:
        image: Input image tensor [B, C, H, W] in range [0, 1] or [0, 255]
    
    Returns:
        luminance: Average luminance value [B]
    """
    if image.max() <= 1.0:
        image = image * 255.0
    
    if image.shape[1] == 3:
        gray = 0.299 * image[:, 0] + 0.587 * image[:, 1] + 0.114 * image[:, 2]
    else:
        gray = image[:, 0]
    
    luminance = gray.mean(dim=[1, 2])
    return luminance


class LuminanceEvaluator(nn.Module):
    """
    Evaluates global illumination level based on average luminance
    
    The threshold of L < 80 was empirically established through analysis
    of the LL-WELD dataset, effectively distinguishing between images
    requiring enhancement and those suitable for direct detection.
    """
    def __init__(self, threshold=80):
        super().__init__()
        self.threshold = threshold

    def forward(self, image):
        luminance = compute_luminance(image)
        needs_enhancement = luminance < self.threshold
        return luminance, needs_enhancement


class LIDetNet(nn.Module):
    """
    LIDet-Net: Low-light Illumination and Defect Detection Network
    
    An end-to-end framework that combines:
    1. Adaptive illumination evaluation and enhancement
    2. Optimized detection module for low-light industrial environments
    
    The system dynamically routes each input image according to a luminance threshold:
    - Images with low illumination (L < 80) are enhanced via Retinex-WeldNet
    - Adequately lit images proceed directly to RE-YOLO detection
    
    Args:
        luminance_threshold: Threshold for low-light determination (default: 80)
        enhancement_cfg: Configuration for Retinex-WeldNet
        detection_model: Pre-initialized detection model (optional)
    """
    def __init__(
        self, 
        luminance_threshold=80,
        enhancement_cfg=None,
        detection_model=None
    ):
        super().__init__()
        
        self.luminance_evaluator = LuminanceEvaluator(luminance_threshold)
        
        if enhancement_cfg is None:
            enhancement_cfg = {
                'n_feat': 32,
                'stage': 1,
                'num_blocks': [2, 2, 2]
            }
        
        self.enhancement_module = RetinexWeldNet(
            in_channels=3,
            out_channels=3,
            **enhancement_cfg
        )
        
        self.detection_model = detection_model
        
    def enhance_image(self, image):
        """Apply Retinex-WeldNet enhancement to low-light images"""
        return self.enhancement_module(image)
    
    def forward(self, image, force_enhance=False):
        """
        Forward pass with dynamic routing based on illumination level
        
        Args:
            image: Input image tensor [B, 3, H, W]
            force_enhance: If True, always apply enhancement
            
        Returns:
            processed_image: Enhanced or original image
            luminance: Computed luminance values
            enhanced_mask: Boolean mask indicating which images were enhanced
        """
        luminance, needs_enhancement = self.luminance_evaluator(image)
        
        if force_enhance:
            needs_enhancement = torch.ones_like(needs_enhancement, dtype=torch.bool)
        
        batch_size = image.shape[0]
        processed_image = image.clone()
        
        if needs_enhancement.any():
            enhanced_indices = torch.where(needs_enhancement)[0]
            low_light_images = image[enhanced_indices]
            enhanced_images = self.enhance_image(low_light_images)
            processed_image[enhanced_indices] = enhanced_images
        
        if self.detection_model is not None:
            detections = self.detection_model(processed_image)
            return processed_image, detections, luminance, needs_enhancement
        
        return processed_image, luminance, needs_enhancement


class LIDetNetInference:
    """
    Inference wrapper for LIDet-Net
    
    Provides convenient methods for:
    1. Image enhancement only
    2. Detection only
    3. Full pipeline (enhancement + detection)
    """
    def __init__(
        self,
        enhancement_weights=None,
        detection_weights=None,
        device='cuda',
        luminance_threshold=80
    ):
        self.device = device
        self.luminance_threshold = luminance_threshold
        
        self.enhancement_model = RetinexWeldNet(
            n_feat=32, stage=1, num_blocks=[2, 2, 2]
        ).to(device)
        
        if enhancement_weights is not None:
            self.enhancement_model.load_state_dict(
                torch.load(enhancement_weights, map_location=device)
            )
        
        self.enhancement_model.eval()
        self.detection_model = None
        
        if detection_weights is not None:
            pass

    def compute_luminance(self, image):
        """Compute luminance from numpy image or tensor"""
        if isinstance(image, np.ndarray):
            if len(image.shape) == 3:
                gray = 0.299 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.114 * image[:, :, 2]
            else:
                gray = image
            return gray.mean()
        else:
            return compute_luminance(image).item()

    def needs_enhancement(self, image):
        """Check if image needs enhancement based on luminance"""
        luminance = self.compute_luminance(image)
        return luminance < self.luminance_threshold

    @torch.no_grad()
    def enhance(self, image):
        """
        Enhance a low-light image
        
        Args:
            image: Input image as numpy array [H, W, 3] in range [0, 255]
                   or tensor [B, 3, H, W] in range [0, 1]
        
        Returns:
            Enhanced image in same format as input
        """
        is_numpy = isinstance(image, np.ndarray)
        
        if is_numpy:
            image_tensor = torch.from_numpy(image).float()
            if len(image_tensor.shape) == 3:
                image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)
            image_tensor = image_tensor / 255.0
            image_tensor = image_tensor.to(self.device)
        else:
            image_tensor = image.to(self.device)
        
        enhanced = self.enhancement_model(image_tensor)
        enhanced = torch.clamp(enhanced, 0, 1)
        
        if is_numpy:
            enhanced = enhanced.squeeze(0).permute(1, 2, 0).cpu().numpy()
            enhanced = (enhanced * 255).astype(np.uint8)
        
        return enhanced

    @torch.no_grad()
    def process(self, image, force_enhance=False):
        """
        Process image through full LIDet-Net pipeline
        
        Args:
            image: Input image
            force_enhance: If True, always apply enhancement
            
        Returns:
            processed_image: Enhanced image (if needed) or original
            was_enhanced: Boolean indicating if enhancement was applied
        """
        if force_enhance or self.needs_enhancement(image):
            return self.enhance(image), True
        return image, False


if __name__ == '__main__':
    model = LIDetNet(luminance_threshold=80)
    
    low_light_img = torch.rand(2, 3, 640, 640) * 0.3
    normal_img = torch.rand(2, 3, 640, 640) * 0.8
    
    batch = torch.cat([low_light_img, normal_img], dim=0)
    
    processed, luminance, enhanced_mask = model(batch)
    
    print(f"Input shape: {batch.shape}")
    print(f"Output shape: {processed.shape}")
    print(f"Luminance values: {luminance}")
    print(f"Enhanced mask: {enhanced_mask}")
    
    processed_force, _, _ = model(batch, force_enhance=True)
    print(f"Force enhanced output shape: {processed_force.shape}")
