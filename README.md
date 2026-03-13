# Heart Disease Classification with Neural Networks

A feedforward neural network implementation using **Neurolab** to classify heart disease severity using the **Cleveland Heart Disease dataset**.

The pipeline includes:

- Data cleaning and missing value handling
- One-hot encoding for categorical variables
- Min–Max normalization
- Class imbalance handling with oversampling
- Neural network training with early stopping
- Evaluation using accuracy, F1-score, and confusion matrices

---

# Dataset

This project uses the **Cleveland Heart Disease dataset**.

Required file:  
processed.cleveland.data  

The dataset contains **13 input features** and **1 target variable**.

Target classes:

| Class | Meaning |
|------|--------|
| 0 | No heart disease |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Very severe |

The model performs **multiclass classification (5 classes)**.

---

# Features

The dataset includes both numeric and categorical variables.

## Numeric Features  
[0, 3, 4, 7, 9]  

## Categorical Features  
[1, 2, 5, 6, 8, 10, 11, 12]  

Categorical features are transformed using **One-Hot Encoding**.

---

# Data Preprocessing Pipeline

## 1. Missing Value Handling

Missing values in the dataset are represented as:  
?  

Two strategies are supported:

### Drop Rows
Remove rows containing missing values.

### Imputation (default)

- Numeric features → **median**
- Categorical features → **mode**

---

## 2. Train / Validation / Test Split

The dataset is split using stratified sampling.

| Dataset | Ratio |
|-------|------|
| Train | 65% |
| Validation | 15% |
| Test | 20% |

---

## 3. Class Imbalance Handling

The dataset is imbalanced.

To mitigate this, the training set can be **oversampled** using **Random Oversampling**.

Minority classes are replicated until they reach:  
75% of the largest class  

Oversampling is applied **only to the training set** to prevent data leakage.

---

## 4. Feature Encoding

Categorical features are converted using **One-Hot Encoding**.

Important design choice:

> Categories are fitted only on the training set to avoid data leakage.

---

## 5. Feature Scaling

All inputs are normalized using **Min–Max scaling**:  
X_scaled = (X - min) / (max - min)  

Scaling parameters are fitted **only on the training set**.

---

# Neural Network Architecture

The model is a **feedforward neural network** built using **Neurolab**.

Architecture:  

Input Layer  
↓  
Hidden Layer (8 neurons)  
↓  
Hidden Layer (8 neurons)  
↓  
Output Layer (5 neurons)  


### Activation Function

All layers use:  
LogSig (Sigmoid)  

---

# Training Configuration

| Parameter | Value |
|----------|------|
| Learning rate | 0.03 |
| Momentum | 0.3 |
| Max epochs | 10000 |
| Evaluation interval | 50 epochs |
| Early stopping patience | 25 evaluations |

Training algorithm:  
Gradient Descent with Momentum (train_gdm)  

---

# Soft Targets

Instead of strict one-hot labels, the model uses **soft targets**:  
Correct class = 0.95  
Other classes = 0.05  

This improves training stability when using **Sigmoid + MSE**.

---

# Early Stopping

Training stops when the **validation Macro F1-score** stops improving.

Process:

1. Evaluate every **50 epochs**
2. Track the best validation Macro-F1
3. If no improvement for **25 evaluations**, training stops
4. Best weights are restored

---

# Evaluation Metrics

The model is evaluated using:

- Accuracy
- Macro F1-score
- Weighted F1-score
- Per-class classification report
- Confusion matrix

Example outputs include:

- Validation metrics
- Test metrics
- Per-class precision and recall
- Confusion matrix

---

# Visualizations

Two plots are generated:

### Training Error  
Training MSE vs Epochs  

### Confusion Matrix

Displayed for the **test dataset**.

---

# Requirements

Install dependencies:  

pip install numpy matplotlib scikit-learn neurolab  
project/
│
├── processed.cleveland.data
├── main.py
└── README.md  

---

# Running the Project

Run the script: python main.py  

The script will:

1. Load and analyze the dataset

2. Clean and preprocess the data

3. Train the neural network

4. Evaluate the model

5. Display performance metrics and plots

---

# Reproducibility

The project uses a fixed random seed: SEED = 42  

This ensures reproducible:
- dataset splits
- oversampling
- neural network initialization

---

# Possible Improvements

Future work could include:  

- Cross-validation

- Hyperparameter tuning

- Alternative optimizers (Adam, RMSprop)

- Regularization techniques

- Implementation with PyTorch or TensorFlow

---

# License

This project is intended for educational and research purposes.

