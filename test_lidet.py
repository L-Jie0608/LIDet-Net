"""
LIDet-Net Testing Script

This script provides inference utilities for the complete LIDet-Net framework.

Usage:
    # Test enhancement only
    python test_lidet.py --mode enhancement --weights pretrained/retinex_weldnet.pth --input test_images/
    
    # Test detection only
    python test_lidet.py --mode detection --weights pretrained/reyolo.pt --input test_images/
    
    # Full pipeline
    python test_lidet.py --mode full --enhancement_weights pretrained/retinex_weldnet.pth --detection_weights pretrained/reyolo.pt --input test_images/
"""

import argparse
import os
import cv2
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

from retinex_weldnet import RetinexWeldNet
from lidet_net import compute_luminance


def load_image(image_path):
    """Load image and convert to tensor"""
    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def save_image(image, save_path):
    """Save image from numpy array or tensor"""
    if isinstance(image, torch.Tensor):
        image = image.squeeze().permute(1, 2, 0).cpu().numpy()
        image = (image * 255).clip(0, 255).astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(save_path), image)


def test_enhancement(weights_path, input_path, output_path, device='cuda'):
    """Test Retinex-WeldNet enhancement module"""
    print("Testing Retinex-WeldNet enhancement...")
    
    model = RetinexWeldNet(n_feat=32, stage=1, num_blocks=[2, 2, 2])
    
    if weights_path and os.path.exists(weights_path):
        state_dict = torch.load(weights_path, map_location=device)
        if 'params' in state_dict:
            state_dict = state_dict['params']
        model.load_state_dict(state_dict, strict=False)
        print(f"Loaded weights from {weights_path}")
    
    model = model.to(device)
    model.eval()
    
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if input_path.is_file():
        image_files = [input_path]
    else:
        image_files = list(input_path.glob('*.jpg')) + list(input_path.glob('*.png'))
    
    with torch.no_grad():
        for img_path in tqdm(image_files, desc="Enhancing"):
            img = load_image(img_path)
            h, w = img.shape[:2]
            
            img_tensor = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0) / 255.0
            img_tensor = img_tensor.to(device)
            
            enhanced = model(img_tensor)
            enhanced = torch.clamp(enhanced, 0, 1)
            
            save_name = output_path / f"enhanced_{img_path.name}"
            save_image(enhanced, save_name)
    
    print(f"Enhanced images saved to {output_path}")


def test_detection(weights_path, input_path, output_path, conf_thresh=0.25, device='cuda'):
    """Test RE-YOLO detection module"""
    print("Testing RE-YOLO detection...")
    
    import sys
    sys.path.insert(0, str(Path(__file__).parent / 'YOLOv11'))
    from ultralytics import YOLO
    
    model = YOLO(weights_path)
    
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    results = model.predict(
        source=str(input_path),
        conf=conf_thresh,
        save=True,
        project=str(output_path),
        name='detection_results',
        exist_ok=True
    )
    
    print(f"Detection results saved to {output_path}")
    return results


def test_full_pipeline(enhancement_weights, detection_weights, input_path, output_path,
                       luminance_threshold=80, device='cuda'):
    """Test full LIDet-Net pipeline"""
    print("Testing full LIDet-Net pipeline...")
    
    enhancement_model = RetinexWeldNet(n_feat=32, stage=1, num_blocks=[2, 2, 2])
    if enhancement_weights and os.path.exists(enhancement_weights):
        state_dict = torch.load(enhancement_weights, map_location=device)
        if 'params' in state_dict:
            state_dict = state_dict['params']
        enhancement_model.load_state_dict(state_dict, strict=False)
    enhancement_model = enhancement_model.to(device)
    enhancement_model.eval()
    
    import sys
    sys.path.insert(0, str(Path(__file__).parent / 'YOLOv11'))
    from ultralytics import YOLO
    detection_model = YOLO(detection_weights)
    
    input_path = Path(input_path)
    output_path = Path(output_path)
    enhanced_path = output_path / 'enhanced'
    detection_path = output_path / 'detection'
    enhanced_path.mkdir(parents=True, exist_ok=True)
    detection_path.mkdir(parents=True, exist_ok=True)
    
    if input_path.is_file():
        image_files = [input_path]
    else:
        image_files = list(input_path.glob('*.jpg')) + list(input_path.glob('*.png'))
    
    enhanced_count = 0
    direct_count = 0
    
    with torch.no_grad():
        for img_path in tqdm(image_files, desc="Processing"):
            img = load_image(img_path)
            
            img_tensor = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0) / 255.0
            img_tensor = img_tensor.to(device)
            
            luminance = compute_luminance(img_tensor).item()
            
            if luminance < luminance_threshold:
                processed = enhancement_model(img_tensor)
                processed = torch.clamp(processed, 0, 1)
                enhanced_count += 1
                
                enhanced_save = enhanced_path / f"enhanced_{img_path.name}"
                save_image(processed, enhanced_save)
                detect_input = str(enhanced_save)
            else:
                direct_count += 1
                detect_input = str(img_path)
            
            detection_model.predict(
                source=detect_input,
                conf=0.25,
                save=True,
                project=str(detection_path),
                name=img_path.stem,
                exist_ok=True
            )
    
    print(f"Processing complete!")
    print(f"  Enhanced images: {enhanced_count}")
    print(f"  Direct detection: {direct_count}")
    print(f"  Results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='LIDet-Net Testing Script')
    parser.add_argument('--mode', type=str, choices=['enhancement', 'detection', 'full'],
                        default='full', help='Testing mode')
    parser.add_argument('--weights', type=str, default=None,
                        help='Model weights (for single mode)')
    parser.add_argument('--enhancement_weights', type=str, default=None,
                        help='Enhancement model weights')
    parser.add_argument('--detection_weights', type=str, default=None,
                        help='Detection model weights')
    parser.add_argument('--input', type=str, required=True,
                        help='Input image or directory')
    parser.add_argument('--output', type=str, default='results',
                        help='Output directory')
    parser.add_argument('--luminance_threshold', type=int, default=80,
                        help='Luminance threshold for enhancement')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Detection confidence threshold')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    
    args = parser.parse_args()
    
    if args.mode == 'enhancement':
        weights = args.weights or args.enhancement_weights
        test_enhancement(weights, args.input, args.output, args.device)
    elif args.mode == 'detection':
        weights = args.weights or args.detection_weights
        test_detection(weights, args.input, args.output, args.conf, args.device)
    elif args.mode == 'full':
        test_full_pipeline(
            args.enhancement_weights, args.detection_weights,
            args.input, args.output, args.luminance_threshold, args.device
        )


if __name__ == '__main__':
    main()
