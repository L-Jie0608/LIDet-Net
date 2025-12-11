# LIDet-Net: A Framework for Weld Defect Detection in Low-Light Industrial Environments

<div align="center">

[![Paper](https://img.shields.io/badge/Paper-LIDet--Net-blue)](https://github.com/L-Jie0608/LIDet-Net)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

## Introduction

LIDet-Net is an end-to-end framework designed for weld defect detection in low-light industrial environments. The proposed method effectively addresses key challenges including insufficient illumination, blurred defect boundaries, and small-target detection.

LIDet-Net consists of two main components:
- **Retinex-WeldNet**: A dynamic illumination enhancement module based on Retinex theory
- **RE-YOLO**: A multi-scale object detection module with re-calibrated feature pyramid network

## Framework Architecture

<div align="center">
<img src="figure/framework.png" width="800px">
</div>

The system captures images via an industrial camera and evaluates the global illumination level based on average luminance. Based on this assessment, LIDet-Net dynamically routes each input image according to a luminance threshold:
- Images with low illumination (L < 80) are enhanced via Retinex-WeldNet before detection
- Adequately lit images proceed directly to RE-YOLO detection

## Key Features

### Retinex-WeldNet
Based on Retinex theory, this framework enhances low-light weld images through:
- **Illumination Estimator (IE)**: Models complex illumination distributions and dynamically adjusts global brightness
- **Visual Restoration Unit (VRU)**: Performs noise suppression and texture recovery
- **Dynamic Fusion Model (DFM)**: Integrates IGA, CBAM, LN, and FFN for adaptive feature refinement

### RE-YOLO
An improved YOLOv11-based detector featuring:
- **Re-Calibrated Feature Pyramid Network (RC-FPN)**: Replaces standard FPN with SBA-based feature fusion
- **Selective Boundary Aggregation (SBA)**: Adaptively fuses multi-scale features with emphasis on boundary cues
- **P2 Detection Head**: Dedicated detection head for extremely small defects

## Installation

### Requirements
- Python >= 3.8
- PyTorch >= 2.0.0
- CUDA >= 11.8

### Setup Environment

```bash
# Create conda environment
conda create -n lidet python=3.9 -y
conda activate lidet

# Install PyTorch
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia

# Install dependencies
pip install -r requirements.txt

# Install BasicSR for enhancement module
cd Enhancement
python setup.py develop --no_cuda_ext
```

## Dataset

### LL-WELD Dataset
A custom low-light weld defect dataset containing 4 defect types:
- Porosity
- Burn-through
- Weld spatter
- Slag inclusion

The dataset can be downloaded from [Google Drive](https://drive.google.com/file/d/1U9nkMY0JAcFVqMqMS0Faq5IJSeuo2TFv/view?usp=sharing).

### Dataset Structure
```
data/
├── LL-WELD/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
```

## Usage

### Training

#### Train Retinex-WeldNet (Enhancement)
```bash
python basicsr/train.py --opt Options/RetinexWeldNet_LLWELD.yml
```

#### Train RE-YOLO (Detection)
```bash
cd YOLOv11
python train.py --model ultralytics/cfg/models/11/yolo11-REYOLO.yaml --data LL-WELD.yaml --epochs 200
```

### Testing

#### Low-Light Enhancement
```bash
python Enhancement/test_enhancement.py --weights pretrained/retinex_weldnet.pth --input data/test_images
```

#### Defect Detection
```bash
cd YOLOv11
python val.py --model pretrained/reyolo.pt --data LL-WELD.yaml
```

#### Full Pipeline (LIDet-Net)
```python
from lidet_net import LIDetNet

model = LIDetNet(luminance_threshold=80)
processed_image, luminance, enhanced_mask = model(input_image)
```

## Results

### Low-Light Enhancement Performance

| Method | LL-WELD PSNR | LL-WELD SSIM | LL-NEU-DET PSNR | LL-NEU-DET SSIM |
|--------|--------------|--------------|-----------------|-----------------|
| Retinex-Net | 25.09 | 0.689 | 31.781 | 0.705 |
| URetinex-Net | 28.025 | 0.736 | 32.139 | 0.686 |
| Retinexformer | 32.52 | 0.899 | 34.12 | 0.964 |
| **Retinex-WeldNet** | **34.86** | **0.921** | **35.71** | **0.980** |

### Object Detection Performance

| Method | LL-WELD mAP | LL-NEU-DET mAP | LL-PCB-DET mAP |
|--------|-------------|----------------|----------------|
| YOLOv8 | 82.3% | 71.7% | 83.5% |
| YOLOv10 | 81.4% | 69.3% | 87.9% |
| YOLOv11 | 82.8% | 73.9% | 89.4% |
| RT-DETR | 88.5% | 75.2% | 92.2% |
| **LIDet-Net** | **91.1%** | **77.7%** | **94.5%** |

### Ablation Study

| Configuration | mAP | Precision | Recall |
|---------------|-----|-----------|--------|
| YOLOv11 (baseline) | 84.5% | 84.8% | 79.1% |
| + P2 Head (P-YOLO) | 87.3% | 86.0% | 82.1% |
| + SBA (RC-YOLO) | 88.4% | 86.6% | 83.8% |
| + P2 + SBA (RE-YOLO) | 91.1% | 87.7% | 86.8% |

## Core Code Structure

```
LIDet-Net/
├── retinex_weldnet.py      # Retinex-WeldNet implementation
├── sba_module.py           # SBA and RC-FPN modules
├── lidet_net.py            # Main LIDet-Net framework
├── Enhancement/            # Low-light enhancement module
├── YOLOv11/                # Detection module
│   └── ultralytics/
│       ├── cfg/models/11/
│       │   └── yolo11-REYOLO.yaml  # RE-YOLO configuration
│       └── nn/Addmodules/
│           └── SBA.py      # SBA module for YOLO
└── Options/                # Training configurations
```

## Citation

If you find this work useful, please cite our paper:

```bibtex
@article{luo2025lidetnet,
  title={LIDet-Net: A framework for weld defect detection in low-light industrial environments},
  author={Luo, Yuan and Ling, Jie and Zhang, Haiping and Chen, Fanghuai and Xiao, Xinhui and Liu, Xiaofan and Lu, Naiwei},
  journal={},
  year={2025}
}
```

## Acknowledgments

This work was supported by:
- National Natural Science Foundation of China (52408175, 52478128, 52178108)
- Hunan Province Graduate Research Innovation Project (LXBZZ2024324)
- Shenzhen Science and Technology Planning Project (CJGJZD20220517141800001)

## License

This project is released under the MIT License.

## Contact

For questions or issues, please contact:
- Email: lunaiwei@csust.edu.cn
- GitHub: [https://github.com/L-Jie0608/LIDet-Net](https://github.com/L-Jie0608/LIDet-Net)
