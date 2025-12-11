"""
LIDet-Net Training Script

This script provides training utilities for the complete LIDet-Net framework:
1. Train Retinex-WeldNet for low-light enhancement
2. Train RE-YOLO for defect detection
3. End-to-end training pipeline

Usage:
    # Train enhancement module
    python train_lidet.py --mode enhancement --config Options/RetinexWeldNet_LLWELD.yml
    
    # Train detection module
    python train_lidet.py --mode detection --model yolo11-REYOLO.yaml --data LL-WELD.yaml
    
    # Full pipeline
    python train_lidet.py --mode full --enhancement_weights pretrained/retinex_weldnet.pth
"""

import argparse
import os
import sys
from pathlib import Path

def train_enhancement(config_path):
    """Train Retinex-WeldNet enhancement module"""
    print("Training Retinex-WeldNet...")
    
    sys.path.insert(0, str(Path(__file__).parent / 'basicsr'))
    from basicsr.train import main as train_main
    
    import argparse
    args = argparse.Namespace(
        opt=config_path,
        launcher='none',
        auto_resume=False,
        debug=False,
        local_rank=0,
        force_yml=None
    )
    
    train_main(args)


def train_detection(model_yaml, data_yaml, epochs=200, batch_size=16, imgsz=640):
    """Train RE-YOLO detection module"""
    print("Training RE-YOLO...")
    
    sys.path.insert(0, str(Path(__file__).parent / 'YOLOv11'))
    from ultralytics import YOLO
    
    model_path = Path(__file__).parent / 'YOLOv11' / 'ultralytics' / 'cfg' / 'models' / '11' / model_yaml
    data_path = Path(__file__).parent / 'YOLOv11' / data_yaml
    
    model = YOLO(str(model_path))
    
    results = model.train(
        data=str(data_path),
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        patience=100,
        save=True,
        device=0,
        workers=8,
        project='runs/detect',
        name='reyolo_llweld',
        exist_ok=True,
        pretrained=False,
        optimizer='SGD',
        lr0=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
    )
    
    return results


def main():
    parser = argparse.ArgumentParser(description='LIDet-Net Training Script')
    parser.add_argument('--mode', type=str, choices=['enhancement', 'detection', 'full'],
                        default='detection', help='Training mode')
    parser.add_argument('--config', type=str, default='Options/RetinexWeldNet_LLWELD.yml',
                        help='Config file for enhancement training')
    parser.add_argument('--model', type=str, default='yolo11-REYOLO-simple.yaml',
                        help='Model yaml for detection training')
    parser.add_argument('--data', type=str, default='LL-WELD.yaml',
                        help='Data yaml for detection training')
    parser.add_argument('--epochs', type=int, default=200, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640, help='Image size')
    parser.add_argument('--enhancement_weights', type=str, default=None,
                        help='Pre-trained enhancement weights for full pipeline')
    
    args = parser.parse_args()
    
    if args.mode == 'enhancement':
        train_enhancement(args.config)
    elif args.mode == 'detection':
        train_detection(args.model, args.data, args.epochs, args.batch_size, args.imgsz)
    elif args.mode == 'full':
        print("Full pipeline training...")
        if args.enhancement_weights is None:
            print("Step 1: Training enhancement module...")
            train_enhancement(args.config)
        else:
            print(f"Using pre-trained enhancement weights: {args.enhancement_weights}")
        
        print("Step 2: Training detection module...")
        train_detection(args.model, args.data, args.epochs, args.batch_size, args.imgsz)
        
        print("Training complete!")


if __name__ == '__main__':
    main()
