# LSTM-Based Fraud Detection Using Deep Learning

A PyTorch implementation of an LSTM model for sequential credit-card transaction fraud detection.

## Dataset

Download the **Credit Card Fraud Detection** dataset from Kaggle and place `creditcard.csv` in the project root. The CSV must contain a binary target column named `Class` (0 = legitimate, 1 = fraud).

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Project structure

```text
Tanjiro/
├── README.md
├── fraud_detection_lstm.py
├── requirements.txt
└── .gitignore
```

## Setup

Python 3.10+ is recommended.

```bash
git clone https://github.com/Arafat-shuvo/Tanjiro.git
cd Tanjiro
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train and evaluate

After placing `creditcard.csv` in the repository root:

```bash
python fraud_detection_lstm.py --data creditcard.csv --epochs 15 --seq-len 10
```

Optional arguments: `--batch-size`, `--hidden-size`, `--lr`, `--seed`, and `--output`. The script automatically uses CUDA when available.

## Methodology

1. Reads numeric transaction features and the `Class` label.
2. Preserves row order and splits chronologically (70% train, 15% validation, 15% test).
3. Fits `StandardScaler` on training data only.
4. Converts each partition into sliding transaction sequences. Each sequence is labeled using its final transaction.
5. Trains a stacked LSTM using weighted `BCEWithLogitsLoss` to address class imbalance.
6. Selects the checkpoint with the lowest validation loss and evaluates on the held-out test partition.

## Outputs

The `artifacts/` directory contains the trained model checkpoint, fitted scaler, and `test_metrics.json` with precision, recall, F1, average precision, ROC-AUC, and confusion matrix.

## Important notes

- This is an educational research baseline, not a production fraud-screening system.
- The dataset is highly imbalanced; accuracy alone is misleading.
- The code uses original CSV row order as a proxy for transaction order. For real sequential modeling, group transactions by account/cardholder and sort by timestamp before creating sequences.
- The default 0.5 threshold may not be optimal. Choose a threshold using validation data and the costs of false positives and false negatives.
- No performance result is claimed in advance; metrics are generated when you run the experiment.

---

## 💖 Support My Work

If you find this project helpful, consider supporting my work on Patreon.

[![Support me on Patreon](https://img.shields.io/badge/Support%20me%20on-Patreon-FF424D?style=for-the-badge&logo=patreon&logoColor=white)](https://www.patreon.com/ArafatShuvo)
