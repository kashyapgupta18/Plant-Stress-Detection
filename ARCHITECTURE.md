# PhytoSense AI — System Architecture

## Overview
PhytoSense is an end-to-end deep learning framework for plant stress detection.

## Pipeline
1. Input Image Preprocessing & Leaf Verification
2. Tri-Model Inference (Custom CNN, ResNet50, EfficientNet-B3)
3. Grad-CAM Explainability Heatmap Generation
4. Severity Estimation and Treatment Formulation
5. Multi-Channel Interfaces (Flask Web App, Telegram Bot)
6. State Persistence with SQLite
