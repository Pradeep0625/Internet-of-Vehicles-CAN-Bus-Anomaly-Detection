# Anomaly Detection in IoV CAN Bus Traffic Using VAE-LSTM with Attention Mechanism

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10%2B-orange?logo=tensorflow)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![IEEE Paper](https://img.shields.io/badge/Paper-IEEE-blue?logo=ieee)](https://ieeexplore.ieee.org/document/10823311)

> **Published Research Paper** — IEEE Xplore  
> *Anomaly Detection in IoV Can Bus Traffic Using Variational Autoencoder-LSTM with Attention Mechanism*  
> **Pradeep C** | Karunya Institute of Technology and Sciences

---

## 📌 Overview

This repository contains the official implementation of our published research on **anomaly detection in Internet of Vehicles (IoV) CAN bus traffic**. We propose a novel deep learning architecture combining:

- 🔁 **Variational Autoencoder (VAE)** — learns the latent distribution of normal CAN bus traffic
- 🕐 **LSTM** — captures temporal dependencies in sequential CAN bus frames
- 🎯 **Custom Attention Mechanism** — highlights informative time steps for better reconstruction
- 🔊 **Gaussian Noise (Denoising)** — improves encoder robustness

The model is trained **exclusively on BENIGN traffic** (semi-supervised / unsupervised approach). During inference, samples with **high reconstruction error** are flagged as attacks.

---

## 📊 Dataset — CICIoV2024

We use the **CICIoV2024** dataset, a realistic IoV benchmark containing CAN bus traffic with multiple attack types.

| Class | Samples |
|---|---|
| BENIGN | 1,223,737 |
| DoS | 74,663 |
| RPM | 54,900 |
| SPEED | 24,951 |
| STEERING_WHEEL | 19,977 |
| GAS | 9,991 |
| **Total** | **1,408,219** |

**Features used**: `ID`, `DATA_0` – `DATA_7` (9 CAN frame fields)

---

## 🏗️ Model Architecture

```
Input (N, 1, 9)
     │
     ▼
GaussianNoise(σ=0.1)          ← Denoising VAE
     │
     ▼
LSTM(64, relu, return_seq=True) ← Temporal pattern capture
     │
     ▼
AttentionLayer(units=32)       ← Focus on key time steps
     │
     ▼
Dense(32, relu) → Dropout(0.3)
     │
     ├──► z_mean (Dense, dim=2)
     │
     └──► z_log_var (Dense, dim=2)
              │
              ▼
         KL Divergence Loss (−0.5 × Σ[1 + log_var − mean² − exp(log_var)])
              │
              ▼
         Reparameterization: z = mean + ε × exp(0.5 × log_var)
              │
              ▼
         Dense(32, relu) → Dropout(0.3) → RepeatVector(1)
              │
              ▼
         LSTM(64, relu, return_seq=True) ← Decoder
              │
              ▼
         TimeDistributed(Dense(9, sigmoid)) ← Reconstructed Output (N, 1, 9)
```

**Loss Function**: `L_total = MSE(input, reconstructed) + KL_divergence`

---


## 📁 Project Structure

```
IoV-CAN-Bus-Anomaly-Detection/
├── data/
│   └── raw/                   # Place CICIoV2024.csv here
├── notebooks/
│   ├── 01_EDA.ipynb           # Exploratory Data Analysis
│   └── 02_Demo.ipynb          # End-to-end demo
├── src/
│   ├── data/dataset.py        # Data loading & preprocessing
│   ├── models/
│   │   ├── attention.py       # Custom Attention Layer
│   │   ├── losses.py          # KL Loss Layer + VAE loss
│   │   └── vae_lstm.py        # VAE-LSTM model builder
│   ├── training/trainer.py    # Training loop & callbacks
│   ├── evaluation/evaluator.py # Metrics & threshold detection
│   └── utils/
│       ├── config.py          # YAML config loader
│       ├── logger.py          # Structured logging
│       └── visualization.py   # All plotting functions
├── configs/config.yaml        # All hyperparameters
├── outputs/                   # Auto-generated model, plots, metrics
├── tests/test_model.py        # Unit tests
├── main.py                    # Entry point
├── requirements.txt
└── LICENSE
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/IoV-CAN-Bus-Anomaly-Detection.git
cd IoV-CAN-Bus-Anomaly-Detection
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Add Dataset
Download **CICIoV2024.csv** and place it in:
```
data/raw/CICIoV2024.csv
```

---

## 🚀 Running the Pipeline

```bash
python main.py --config configs/config.yaml
```

This will:
1. Load and preprocess the CICIoV2024 dataset
2. Train the VAE-LSTM on BENIGN traffic only
3. Compute anomaly threshold 
4. Evaluate on all attack types
5. Save model, metrics, and plots to `outputs/`

---


## ⚙️ Configuration

All hyperparameters are controlled via [`configs/config.yaml`](configs/config.yaml):

```yaml
model:
  latent_dim: 2
  lstm_units: 64
  attention_units: 32
  dropout_rate: 0.3

training:
  epochs: 10
  batch_size: 64
  learning_rate: 0.001
  patience: 5

```

---

## 📄 Citation

If you use this code in your research, please cite our paper:

```bibtex
@INPROCEEDINGS{pradeep2024iov,
  author    = {Pradeep C},
  title     = {Anomaly Detection in IoV Can Bus Traffic Using Variational
               Autoencoder-LSTM with Attention Mechanism},
  booktitle = {IEEE},
  year      = {2024},
  url       = {https://ieeexplore.ieee.org/document/10823311},
  doi       = {10.1109/IEEEXPLORE.10823311}
}
```

> 🔗 **Paper Link**: [IEEE Xplore — Document 10823311](https://ieeexplore.ieee.org/document/10823311)

---

## 👤 Author

**Pradeep C**  
Karunya Institute of Technology and Sciences  

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).
