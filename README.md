# DLAD: Explainable Deep Learning-Based Tuberculosis Detection

An explainable deep learning system for detecting Tuberculosis (TB) from chest X-ray images using multi-task learning, residual convolutional networks, global-context attention, lesion localization, and lung segmentation.

## Overview

DLAD is a computer vision-based medical imaging project designed to classify chest X-ray images into Tuberculosis and Normal categories.

The system combines image enhancement, multi-scale feature extraction, global-context modeling, and an ensemble of deep learning models to perform classification, localization, and segmentation.

It also generates visual explanations using localization heatmaps and segmentation masks to make model predictions more interpretable.

## Key Features

- **Medical Image Preprocessing:** Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) and Unsharp Masking to improve image contrast and highlight pulmonary structures.
- **Multi-Task Learning:** Performs three tasks simultaneously: TB classification, abnormality localization, and lung segmentation.
- **Residual CNN Architecture:** Uses residual blocks for hierarchical feature extraction.
- **Global Context Modeling:** Incorporates a lightweight VMamba-style global-context attention block to capture spatial relationships.
- **Multi-Scale Feature Fusion:** Combines features from different network stages to improve pathological representation.
- **Ensemble Learning:** Combines three independently trained models through prediction averaging.
- **Clinical Threshold Calibration:** Uses ROC analysis and sensitivity-oriented threshold selection for classification decisions.
- **Explainability:** Generates localization heatmaps, segmentation visualizations, and structured clinical-style prediction reports.

## Model Architecture

The proposed DLAD architecture consists of the following components:

1. **Image Preprocessing:** CLAHE and Unsharp Masking.
2. **Feature Extraction:** Residual CNN backbone.
3. **Global Context:** Lightweight attention-based global-context block.
4. **Multi-Scale Fusion:** Integration of hierarchical feature representations.
5. **Classification Head:** Predicts the probability of Tuberculosis.
6. **Localization Head:** Produces spatial abnormality probability maps.
7. **Segmentation Decoder:** Generates lung segmentation masks.
8. **Ensemble Module:** Averages predictions from three trained models.

The model produces three outputs:

- `pred_cls`: TB classification probability.
- `pred_loc`: Abnormality localization map.
- `pred_seg`: Lung segmentation probability map.

## Datasets

The implementation uses two publicly available chest X-ray datasets:

- **Montgomery County Chest X-ray Dataset:** Includes chest radiographs and corresponding lung masks.
- **Shenzhen Chest X-ray Dataset:** Provides additional chest radiographs for training and evaluation.

The datasets are combined into a unified dataset pipeline with binary TB/Normal labels.

## Technologies Used

- Python
- PyTorch
- OpenCV
- NumPy
- Albumentations
- Scikit-learn
- Matplotlib
- Google Colab

## Training Configuration

- Input Image Resolution: 512 × 512
- Batch Size: 8
- Optimizer: Adam
- Initial Learning Rate: 0.0001
- Training Epochs: 15 per ensemble member
- Number of Ensemble Models: 3
- Loss Function: Custom multi-task loss combining Focal Loss and Binary Cross-Entropy.

## Evaluation Metrics

The implementation evaluates the classification model using:

- Accuracy
- Precision
- Recall (Sensitivity)
- Specificity
- Area Under the ROC Curve (AUROC)
- Confusion Matrix

It also performs ROC-based threshold calibration, including sensitivity-oriented threshold selection.

## Explainability and Clinical Reporting

The system generates visualizations including:

- Original chest X-ray image.
- Combined clinical explainability heatmap.
- Abnormality localization heatmap.
- Predicted lung segmentation mask.

A structured clinical-style report summarizes TB probability, lesion strength, estimated affected area, and predicted classification.

## Repository Structure

```text
DLAD-TB-Detection/
│
├── DLAD2.ipynb
├── README.md
├── requirements.txt
├── checkpoints/
│   └── task15_shenzhen_final.pth
│
└── datasets/
    ├── Montgomery/
    └── Shenzhen/
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/DLAD-TB-Detection.git
cd DLAD-TB-Detection
```

2. Install dependencies:

```bash
pip install torch torchvision
pip install opencv-python numpy matplotlib
pip install albumentations scikit-learn pillow
```

3. Download the Montgomery and Shenzhen datasets from their respective official sources.

4. Update dataset paths in the notebook according to your environment.

5. Open `DLAD2.ipynb` in Google Colab or Jupyter Notebook.

6. Execute the notebook cells to preprocess the images, train the ensemble, evaluate the model, and generate explainability visualizations.

## Model Checkpoint

The trained ensemble checkpoint contains the model state dictionary and the calibrated clinical classification threshold.

## Disclaimer

This project is an academic research prototype developed for medical image analysis and educational purposes. Its predictions are not clinically validated and must not be used as a substitute for professional medical diagnosis.
