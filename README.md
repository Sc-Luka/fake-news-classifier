# Fake News Classifier

A simple **PyTorch neural network** for classifying news articles as **Fake** or **Real**.

---

## Dataset

The model uses two CSV files:

- `Fake.csv` — contains fake news articles  
- `True.csv` — contains real news articles  

Each file should have a column named `text` with the news content.

---

## Features

- Test Loss: 0.0969
- Test Accuracy: 0.9889

- **CountVectorizer** for text vectorization (`max_features=5000`, English stop words removed)  
- **Neural Network** architecture:
  - Input layer → 128 neurons → GELU  
  - Hidden layer → 64 neurons → GELU  
  - Output layer → 2 neurons (Fake/Real)
  - Dropout (0.5) for regularization
- **Optimizer:** Adam  
- **Loss Function:** CrossEntropyLoss  
- **Device:** GPU if available  

---

## Usage

### 1. Install dependencies
```bash
pip install torch torchvision pandas scikit-learn matplotlib
