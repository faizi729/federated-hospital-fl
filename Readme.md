# Federated Learning for Hospital Readmission Prediction

## Overview
This project simulates a **Federated Learning (FL)** setup across 3 hospitals to predict **30-day patient readmission** without sharing raw patient data between hospitals.

Instead of pooling sensitive data into one central server, each hospital trains a local model and only shares **model weights** — preserving patient privacy.

---

## Key Results
| Model | AUC Score |
|---|---|
| Federated Learning | 0.862 |
| Centralized (baseline) | 0.883 |
| Gap | 0.021 (only 2%!) |

> FL achieves 97.6% of centralized performance without any hospital sharing raw data ✅

---

## Dataset
- **Synthea** — Open source synthetic EHR data
- 1,163 patients | 61,459 encounters | 18 CSV files
- No restrictions, no credentialing required
- Download: https://synthea.mitre.org/downloads

---

## Project Structure
federated-hospital-fl/
├── data/                  ← Synthea CSV files
├── federated_learning.ipynb  ← Main notebook
├── fl_results.png         ← Output visualization
└── README.md

---

## How It Works

### 1. Data Preparation
- Load patient, encounter, condition data from Synthea
- Engineer features: age, gender, race, encounter type, cost, condition count
- Create target variable: readmitted within 30 days

### 2. Hospital Simulation
- Split 1,163 patients into 3 hospitals by patient ID
- Each hospital scales its own data independently
- No raw data is ever shared between hospitals

### 3. Federated Training (FedAvg)
- Each hospital trains a local MLP model (64→32 hidden layers)
- Only model weights are shared with a central aggregator
- Weights are averaged proportional to hospital size
- Process repeats for 10 communication rounds

### 4. Evaluation
- FL model evaluated on each hospital independently
- Compared against a centralized baseline (all data pooled)

---

## Tech Stack
- Python 3.10
- pandas, numpy
- scikit-learn (MLPClassifier, StandardScaler)
- matplotlib
- Synthea (dataset)

---

## How to Run
```bash
# Clone repo
git clone https://github.com/yourusername/federated-hospital-fl
cd federated-hospital-fl

# Install dependencies
pip install pandas numpy scikit-learn matplotlib jupyter

# Add Synthea CSVs to data/ folder

# Run notebook
jupyter notebook federated_learning.ipynb
```

---

## Why Federated Learning?
Healthcare data is highly sensitive and siloed across hospitals. Sharing raw patient records raises serious privacy and legal concerns. Federated Learning solves this by:
- Keeping data local at each hospital
- Sharing only model weights
- Achieving near-centralized performance
- Complying with data privacy regulations (HIPAA, GDPR)

---

## Future Work
- Implement with Flower (flwr) framework for production FL
- Add differential privacy to model weight sharing
- Simulate non-IID data across hospitals (different demographics)
- Add more hospitals (5, 10)
- Try more powerful models (XGBoost, Transformer)

---

## Author
**Faiz** — B.Tech AI/ML Student