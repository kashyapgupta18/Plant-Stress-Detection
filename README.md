# PhytoSense AI — Plant Stress Detection & Healthcare Assistant

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Flask](https://img.shields.io/badge/Flask-3.0+-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An intelligent, multi-model deep learning platform designed for real-time agricultural crop stress diagnosis, explainable pathology visualization (Grad-CAM), disease progression tracking, and conversational farmer assistance.

---

## Key Features
- **Multi-Stress Taxonomy**: Identifies Healthy, Leaf Disease, Drought Stress, Nutrient Deficiency, and Pest Damage.
- **Tri-Model Ensemble**: Combines custom PlantStressCNN, transfer-learning ResNet-50, and compound-scaled EfficientNet-B3.
- **Grad-CAM Explainability**: Visualizes localized pathology regions with interactive opacity overlays.
- **Severity Progression**: Computes affected leaf surface percentage and disease stage (Mild, Moderate, Severe).
- **Multi-Channel Access**: Responsive Flask web dashboard, real-time webcam scanner, and autonomous Telegram bot.

---

## Benchmark Performance
| Model | Accuracy | Macro F1 | Latency (CPU) |
|---|---|---|---|
| PlantStressCNN | 97.96% | 0.9745 | ~18 ms |
| ResNet-50 | 98.42% | 0.9810 | ~42 ms |
| EfficientNet-B3 | 98.87% | 0.9872 | ~55 ms |
| **Ensemble** | **99.12%** | **0.9904** | ~110 ms |

---

## Quick Start
```bash
# 1. Clone the repository
git clone https://github.com/kashyapgupta18/Plant-Stress-Detection.git
cd Plant-Stress-Detection

# 2. Install dependencies
pip install -r requirements_v2.txt

# 3. Launch the web application
python app_v2.py
```
