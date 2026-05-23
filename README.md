# CoordPose-6D: RGB-D Object Pose Estimation in Cluttered Scenes 🚀

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![Computer Vision](https://img.shields.io/badge/Task-6D_Pose_Estimation-success)
![License](https://img.shields.io/badge/License-MIT-green)

A modular, production-ready PyTorch implementation for **6D Object Pose Estimation** using RGB-D data (LineMOD dataset). This project aims to accurately predict the 3D rotation (Quaternion) and 3D translation of an object in highly cluttered environments.

---

## ✨ Key Features

* **Pure Pose Evaluation (Bypass Detector):** A standalone evaluation pipeline that directly utilizes Ground Truth masks to isolate and test the raw predictive power of the CoordPose network, bypassing external object detectors like YOLO.
* **Scale Augmentation & Spatial Transforms:** Custom logic to simulate distance variations (Z-axis) during training by dynamically scaling RGB-D images and adjusting Ground Truth translation labels to prevent network overfitting.
* **CoordConv Integration:** Employs explicit coordinate channels (X, Y) concatenated to the input feature maps, allowing the ResNet/MobileNet backbones to maintain spatial awareness.
* **Mathematical Coordinate Recovery:** Implements intrinsic camera matrix (`cam_K`) transformations to accurately recover absolute real-world translations (Tx, Ty, Tz) from cropped input regions.

---

## 📁 Repository Structure

```text
CoordPose-6D/
│
├── dataset.py          # Custom PyTorch Dataset, JSON loading, and Spatial Transforms
├── model.py            # Neural Network architectures (Feature Extractors, CoordConv, PoseNet)
├── metrics.py          # Mathematical utilities, ADD/ADD-S computation, and Normalization
├── visualization.py    # Matplotlib & OpenCV visualizers (2D/3D Bounding Box Projections)
├── train.py            # Training pipeline with Validation and Early Stopping
├── evaluate.py         # Standalone inference and evaluation script
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation

```

---

## ⚙️ Installation

Clone the repository and install the required dependencies:

```bash
git clone [https://github.com/TruongLamNhutAI/6D-Pose-Estimation.git](https://github.com/TruongLamNhutAI/6D-Pose-Estimation.git)
cd 6D-Pose-Estimation
pip install -r requirements.txt

```

---

## 📊 Dataset Preparation

The project is configured for the **LineMOD (LM)** dataset structured in the standard BOP format. Make sure your dataset directory looks like this:

```text
dataset/
├── lm_train/
│   └── train/
│       └── 000015/          # Scene/Object ID (e.g., 15 for Phone)
│           ├── rgb/
│           ├── depth/
│           ├── mask/
│           └── scene_gt.json
├── lm_test_all/
│   └── test/
└── lm_models/
    └── models_eval/
        └── obj_000015.ply   # 3D Mesh of the object

```

---

## 🚀 Usage

### 1. Training the Model

To start the training loop (which automatically splits 10% of the data for validation and applies Early Stopping):

```bash
python train.py

```

> **Note:** Update the `TRAIN_DIR` and `SCENE_ID` paths inside `train.py` before running.

### 2. Evaluating the Model

To run the independent evaluation pipeline and calculate the ADD/ADD-S metrics:

```bash
python evaluate.py

```

---

## 📈 Results & Visualization

The `evaluate.py` script automatically projects the predicted 3D bounding box (Red) versus the Ground Truth (Green) onto the 2D image plane, along with a detailed translation error chart (ΔX, ΔY, ΔZ).

---

## 🔜 Future Work

* [ ] Train on Physically Based Rendering (PBR) datasets (50k+ images) to improve robustness against extreme occlusions.
* [ ] Evaluate on the challenging LineMOD-Occluded (LM-O) dataset.
* [ ] Integrate an End-to-End pipeline with YOLOv8-Seg for real-time inference without Ground Truth masks.

---

*Developed for Computer Vision and Robotics Research.*

```

```
