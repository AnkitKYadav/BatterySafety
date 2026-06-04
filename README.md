# 🔋 BatterySafety: Real-Time Anomaly Detection for Li-Ion Batteries

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![PyBaMM](https://img.shields.io/badge/PyBaMM-Physics-green)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-success)

## 📌 Overview
**BatterySafety** is a scalable, end-to-end machine learning framework designed to detect incipient faults and precursors to thermal runaway in Lithium-ion batteries. Traditional Battery Management Systems (BMS) rely on static thresholds (e.g., $V > 4.2V$) which often fail to detect early-stage degradation. This project utilizes sequential time-series modeling to identify anomalous temporal correlations in Voltage, Current, and Temperature sensor data in real-time.

## 🔬 The Physics-Informed Data Strategy
To build a robust safety detector, a model must understand both ideal electrochemistry and noisy real-world operations. We utilize a **simultaneous training strategy** combining two data domains:
1. **Synthetic Data (PyBaMM):** We simulated thousands of cycles using the Single Particle Model (SPM). We mathematically injected faults (accelerated SEI growth, disabled heat transfer) to generate "Ground Truth" data for catastrophic failures (Internal Short Circuits, Thermal Runaway) which are too rare to find in operational datasets.
2. **Real-World Data (Mendeley):** We integrated operational EV fleet data (Mendeley Anomaly Dataset) to teach the models how to handle sensor noise and stochastic driving load variations.

## 🚀 Key Engineering Features
* **RAM-Efficient Data Streaming:** Implements a custom PyTorch `Dataset` and `DataLoader` with custom collation. This allows the system to stream variable-sized data batches directly from disk, enabling the training of deep learning models on massive datasets (~10 million rows) without Out-of-Memory (OOM) crashes.
* **Multi-Architecture Benchmarking:** Includes modular, from-scratch implementations of 6 different architectures:
  * Sequence Models: **Transformer (Self-Attention)**, **LSTM**, **RNN**
  * Vector Models: **MLP**
  * Classical ML: **Random Forest**, **KNN**
* **Safety-Optimized Training:** Utilizes **Weighted Cross-Entropy Loss** to combat severe class imbalance (99% normal vs 1% faulty data). It heavily penalizes the model for False Negatives (missed faults), prioritizing safety (Recall) over raw Accuracy.

## 📊 Results & Analysis
All models were evaluated on a strict, unseen hold-out test set of **5,111 windowed samples** (~67% Normal, ~33% Abnormal). 

*In safety-critical systems like EV battery monitoring, **Recall for Abnormal events** is the most important metric. A False Positive (false alarm) is an inconvenience; a False Negative (missed fire) is a catastrophe.*

| Model Architecture | Accuracy | Precision (Abnormal) | Recall (Abnormal) | F1-Score (Abnormal) |
| :--- | :--- | :--- | :--- | :--- |
| **Transformer (Large)** | 72.12% | 55.93% | **68.25%** | **61.48%** |
| **MLP (Large)** | 72.37% | 56.57% | 66.53% | 61.14% |
| **Random Forest** | 72.73% | 57.53% | 63.11% | 60.19% |
| **LSTM (Large)** | **73.02%** | 60.53% | 51.78% | 55.82% |
| **KNN (K=20)** | 72.82% | **63.30%** | 42.95% | 51.18% |
| **RNN (Large)** | 70.46% | 58.42% | 34.74% | 43.57% |

### Key Findings:
* **The Safest Model (Transformer):** The Transformer architecture achieved the highest **Recall (68.25%)** and **F1-Score (61.48%)** for abnormal events. Its self-attention mechanism successfully captured long-range, asynchronous physical events (e.g., a current spike causing a delayed temperature rise).
* **The High-Precision Model (LSTM/KNN):** The LSTM and KNN achieved higher accuracy and precision (fewer false alarms) but missed significantly more real faults, making them riskier as primary safety monitors.
* **The Strong Baseline (Random Forest & MLP):** Both Random Forest and MLP performed surprisingly well, proving that detecting magnitude-based violations (e.g., voltage dropping too low) is a powerful predictor even without complex sequential tracking.

## ⚙️ Project Structure
```text
├── configs/                  # YAML configurations for all 6 models
├── data/                     # Raw and processed CSV data (git-ignored)
├── scripts/                  
│   ├── 01_generate_synthetic_data.py  # PyBaMM simulation & fault injection
│   └── 02_prepare_mendeley_data.py    # Real-world data formatting & sub-sampling
├── src/
│   ├── models/               # PyTorch model definitions (Transformer, LSTM, etc.)
│   ├── data_utils.py         # Data streaming, windowing, and manifest generation
│   ├── train.py              # Master training script with resumability
│   └── test.py               # Evaluation, metrics, and confusion matrix generation
├── run_project.sh            # Fully automated master execution script
└── plot_training_log.py      # Generates training/validation loss curves
```

## 🛠️ Usage

**1. Install Dependencies**
```bash
pip install torch pandas numpy scikit-learn pybamm tqdm matplotlib seaborn pyyaml joblib
```

**2. Run the Full Pipeline**
The entire pipeline (data generation, formatting, training, and testing for LSTM and Transformer) is fully automated.
```bash
chmod +x run_project.sh
./run_project.sh
```

**3. Train a Specific Model Manually**
```bash
python src/train.py configs/transformer_config.yaml --resume
python src/train.py configs/rf_config.yaml
```

**4. Evaluate a Model**
*(Note: Use the model's unique `name` defined in its config file, not the path)*
```bash
python src/test.py transformer_large_v1
```

**5. Plot Training Logs**
```bash
python plot_training_log.py transformer_large_v1
```

## 📄 License
This project is licensed under the Apache-2.0 License - see the [LICENSE](LICENSE) file for details.
