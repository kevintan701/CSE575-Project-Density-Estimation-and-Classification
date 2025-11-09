# Density Estimation and Classification

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Machine Learning](https://img.shields.io/badge/ML-Statistical%20ML-orange.svg)](https://github.com)

**CSE 575 Statistical Machine Learning - Project 1**

**Author:** Yuntao(Kevin) Tan  
**Institution:** Arizona State University

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Implementation Details](#-implementation-details)
  - [Feature Extraction](#feature-extraction)
  - [Naive Bayes Classifier](#naive-bayes-classifier)
  - [Binary Logistic Regression](#binary-logistic-regression)
- [Results](#-results)
  - [Performance Summary](#performance-summary)
  - [Visualizations](#visualizations)
  - [Expected Results](#expected-results)
- [Documentation](#-documentation)
- [Requirements Met](#-requirements-met)
- [Technical Highlights](#-technical-highlights)
- [Future Improvements](#-future-improvements)
- [Notes](#-notes)
- [Author](#-author)

---

## 🎯 Project Overview

This project implements **density estimation and binary classification** for handwritten digits 7 and 8 from the MNIST dataset. The project compares two fundamental machine learning approaches:

1. **Naive Bayes Classifier** with 2D Gaussian density estimation (Generative Model)
2. **Binary Logistic Regression** using gradient ascent optimization (Discriminative Model)

### What This Project Demonstrates

- ✅ **Feature Engineering**: Reducing 784-dimensional images to 2D feature vectors (mean and standard deviation)
- ✅ **Density Estimation**: Maximum Likelihood Estimation (MLE) for 2D Gaussian distributions
- ✅ **Generative vs. Discriminative**: Comparative analysis of two classification paradigms
- ✅ **Custom Implementation**: From-scratch implementation of gradient ascent for logistic regression
- ✅ **Comprehensive Visualization**: Decision boundaries, Gaussian contours, and performance metrics

### Project Goals

- Estimate parameters of 2D normal distributions for each digit class using training data
- Perform Naive Bayes classification using estimated distributions
- Train Binary Logistic Regression using gradient ascent (custom implementation)
- Compare and analyze the performance of both approaches

---

## ✨ Key Features

- 🔬 **Custom Algorithms**: Implemented Naive Bayes and Logistic Regression from scratch
- 📊 **Rich Visualizations**: Decision boundaries, Gaussian distribution contours, confusion matrices
- 📈 **Detailed Analysis**: Comprehensive performance metrics and parameter analysis
- 🧮 **Mathematical Rigor**: Well-documented with mathematical formulations and explanations
- 🚀 **Fast Training**: Efficient implementation with training time < 1 second
- 💾 **Model Persistence**: Save and load trained models for future use
- 📝 **Well-Documented**: Extensive inline comments and methodology documentation

---

## 📦 Dataset

The project uses a subset of the **MNIST dataset** containing only digits 7 and 8:

### Training Set
- **Digit 7**: 6,265 samples
- **Digit 8**: 5,851 samples
- **Total**: 12,116 samples

### Test Set
- **Digit 7**: 1,028 samples
- **Digit 8**: 974 samples
- **Total**: 2,002 samples

### Data Source
The MNIST dataset is automatically downloaded from the official source on first run. The dataset contains 70,000 grayscale images of handwritten digits (28×28 pixels), from which we filter only digits 7 and 8.

---

## 📁 Project Structure

```
.
├── data_loader.py                    # MNIST data loading and preprocessing utilities
├── feature_extraction_simple.py      # Feature extraction (mean and std of pixel values)
├── naive_bayes_2d.py                 # 2D Gaussian Naive Bayes classifier implementation
├── logistic_regression_binary.py     # Binary Logistic Regression with gradient ascent
├── main.py                           # Main experiment script and visualization
├── requirements.txt                  # Python dependencies
├── README.md                         # This file
├── METHODOLOGY.md                    # Detailed methodology and mathematical background
├── INTERVIEW_PREPARATION.md          # Interview preparation guide
├── RESUME_PROJECT_DESCRIPTION.md     # Resume project description
│
├── results/                          # Output directory (created after running)
│   ├── figures/                      # Generated plots and visualizations
│   │   ├── feature_distribution.png
│   │   ├── nb_confusion_matrix_binary.png
│   │   ├── nb_gaussian_distributions.png
│   │   ├── lr_confusion_matrix_binary.png
│   │   ├── lr_decision_boundary.png
│   │   └── lr_loglikelihood_history.png
│   ├── nb_model_2d.pkl              # Saved Naive Bayes model
│   ├── lr_model_binary.pkl          # Saved Logistic Regression model
│   └── summary_required.txt         # Detailed experiment summary
│
└── mnist_data/                       # MNIST dataset (downloaded automatically)
    ├── train-images-idx3-ubyte.gz
    ├── train-labels-idx1-ubyte.gz
    ├── t10k-images-idx3-ubyte.gz
    └── t10k-labels-idx1-ubyte.gz
```

---

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Step-by-Step Installation

1. **Clone the repository** (or download the project):
   ```bash
   git clone <repository-url>
   cd density-estimation-classification
   ```

2. **Create a virtual environment** (highly recommended):
   ```bash
   python3 -m venv venv
   ```

3. **Activate the virtual environment**:
   
   **On macOS/Linux:**
   ```bash
   source venv/bin/activate
   ```
   
   **On Windows:**
   ```bash
   venv\Scripts\activate
   ```

4. **Install required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Dependencies

The project requires the following Python packages (see `requirements.txt`):
- `numpy` - Numerical computations
- `scipy` - Scientific computing (multivariate normal distributions)
- `matplotlib` - Plotting and visualization
- `seaborn` - Statistical data visualization
- `scikit-learn` - Metrics and utilities (not used for core algorithms)

---

## 💻 Usage

### Running the Main Experiment

**Important:** Make sure the virtual environment is activated before running the program.

```bash
python main.py
```

### What the Script Does

The main script performs the following steps:

1. **Data Loading**: Downloads MNIST dataset (if not present) and filters to digits 7 and 8
2. **Feature Extraction**: Extracts mean and standard deviation features from images
3. **Model Training**: 
   - Trains Naive Bayes classifier with 2D Gaussian density estimation
   - Trains Binary Logistic Regression using gradient ascent
4. **Evaluation**: Evaluates both models on test data
5. **Visualization**: Generates comprehensive plots and visualizations
6. **Results Saving**: Saves models, results, and visualizations to `results/` directory

### Output

After running, you'll find:

- **Console Output**: Detailed training progress, accuracy metrics, and parameter estimates
- **Visualizations**: Saved in `results/figures/` directory
- **Models**: Saved as `.pkl` files in `results/` directory
- **Summary**: Text file with all results in `results/summary_required.txt`

### Example Output

```
Training samples: 12116
  - Digit 7: 6265
  - Digit 8: 5851

Naive Bayes 2D training completed:
  Classes: [7 8]
  Class priors: [0.517085 0.482915]
  ...

Naive Bayes Results:
  Test Accuracy: 0.7522
  Test Accuracy for digit 7: 0.9183
  Test Accuracy for digit 8: 0.5770
```

---

## 🔬 Implementation Details

### Feature Extraction

**Features Extracted:**
- **Feature 1**: Average (mean) of all pixel values in the image
- **Feature 2**: Standard deviation of all pixel values in the image

**Mathematical Formulation:**

For an image with n pixels (n=784 for MNIST 28×28 images):

```
Mean:    μ = (1/n) × Σ(x_i)  where x_i are pixel values
Std:     σ = sqrt((1/n) × Σ(x_i - μ)²)
```

**Why These Features:**
- **Mean**: Captures overall brightness/intensity of the image
- **Standard Deviation**: Captures variability/contrast in pixel values
- **Compact Representation**: Reduces dimensionality from 784 to 2 while preserving discriminative information

**Assumption:** These two features are independent and each image (represented as a 2D feature vector [μ, σ]) is drawn from a 2D normal distribution.

---

### Naive Bayes Classifier

**Model Type:** Generative Model (models the data distribution)

**Density Estimation:**
- Uses **Maximum Likelihood Estimation (MLE)** to estimate parameters of 2D Gaussian distribution for each class
- Assumes each class follows a 2D multivariate normal distribution: `P(x|y=c) ~ N(μ_c, Σ_c)`

**Parameters Estimated:**

1. **Class Prior**: `P(y=c) = N_c / N_total`
   - Proportion of each class in training data

2. **Mean Vector** (2D): `μ_c = (1/N_c) × Σ(x_i)` for all x_i in class c
   - Sample mean of features for each class

3. **Covariance Matrix** (2×2): `Σ_c = (1/N_c) × Σ((x_i - μ_c)(x_i - μ_c)^T)`
   - Captures variance of each feature (diagonal) and covariance between features (off-diagonal)

**Prediction:**
- Uses **Bayes' theorem**: `P(y=c|x) = P(x|y=c) × P(y=c) / P(x)`
- Computes log probabilities for numerical stability
- Predicts class with highest posterior probability: `y_pred = argmax_c [log P(x|y=c) + log P(y=c)]`

**Key Implementation Details:**
- **Laplace Smoothing**: Applied to covariance estimates to prevent numerical issues
- **Log-space Computations**: Used throughout for numerical stability
- **Full Covariance**: Computes full 2×2 covariance matrices (not just diagonal) to capture feature correlations

---

### Binary Logistic Regression

**Model Type:** Discriminative Model (models the decision boundary directly)

**Model Formulation:**

For binary classification:
```
P(y=1|x) = σ(w^T × x + b) = 1 / (1 + exp(-(w^T × x + b)))
```

where:
- `w` is the weight vector (2D for our 2 features)
- `b` is the bias term
- `σ` is the sigmoid function

**Objective Function:**

Maximizes the **log-likelihood** (not minimizes loss):
```
L(w,b) = Σ[y_i × log(σ(w^T × x_i + b)) + (1-y_i) × log(1 - σ(w^T × x_i + b))]
```

**Gradient Ascent:**

Unlike gradient descent (which minimizes), we use **gradient ascent** to maximize the log-likelihood:

**Gradients:**
- `∇_w L = X^T × (y - h)` where `h = predicted probabilities`
- `∇_b L = Σ(y - h)`

**Update Rule:**
- `w = w + α × ∇_w L`
- `b = b + α × ∇_b L`

where `α` is the learning rate (default: 0.01 with adaptive decay).

**Key Implementation Details:**
- **Custom Implementation**: Implemented from scratch without using sklearn for core algorithms
- **Feature Normalization**: StandardScaler applied for zero mean and unit variance (improves convergence)
- **Class Weighting**: Balanced class weights to handle class imbalance
- **Adaptive Learning Rate**: Exponential decay (0.999^iteration) for better convergence
- **Xavier Initialization**: Better weight initialization for faster convergence
- **Convergence**: Stops when log-likelihood change is below tolerance threshold or max iterations reached
- **Numerical Stability**: Clips sigmoid inputs to prevent overflow

---

## 📊 Results

### Performance Summary

| Metric | Naive Bayes | Logistic Regression |
|--------|-------------|---------------------|
| **Overall Test Accuracy** | 75.22% | **80.27%** |
| **Training Accuracy** | 74.85% | **79.94%** |
| **Digit 7 Accuracy** | **91.83%** | 82.98% |
| **Digit 8 Accuracy** | 57.70% | **77.41%** |
| **Training Time** | **0.0009s** | 7.70s |
| **Generalization Gap** | 0.37% | 0.33% |

### Detailed Results

#### Naive Bayes (2D Gaussian)

**Performance:**
- Training Accuracy: **74.85%**
- Test Accuracy: **75.22%**
- Digit 7 Accuracy: **91.83%** (944 correct out of 1028)
- Digit 8 Accuracy: **57.70%** (562 correct out of 974)

**Estimated Parameters:**

**Class 7:**
- Prior: `P(y=7) = 0.5171`
- Mean: `μ_7 = [0.1145, 0.2876]`
- Covariance Matrix:
  ```
  Σ_7 = [[0.000939, 0.001154],
         [0.001154, 0.001461]]
  ```

**Class 8:**
- Prior: `P(y=8) = 0.4829`
- Mean: `μ_8 = [0.1502, 0.3205]`
- Covariance Matrix:
  ```
  Σ_8 = [[0.001494, 0.001514],
         [0.001514, 0.001598]]
  ```

**Analysis:**
- ✅ Excellent performance on digit 7 (91.83% accuracy)
- ⚠️ Moderate performance on digit 8 (57.70% accuracy)
- ✅ Good generalization (train-test gap: 0.37%)
- ✅ Extremely fast training (< 0.001 seconds)

#### Binary Logistic Regression (Gradient Ascent)

**Performance:**
- Training Accuracy: **79.94%**
- Test Accuracy: **80.27%**
- Digit 7 Accuracy: **82.98%** (853 correct out of 1028)
- Digit 8 Accuracy: **77.41%** (754 correct out of 974)

**Learned Parameters:**
- Weights: `w = [9.424, -7.497]`
- Bias: `b = 0.375`
- Decision Boundary: `9.424 × x1 - 7.497 × x2 + 0.375 = 0`
- Final Log-Likelihood: `-5639.92`
- Iterations: `3426` (converged)

**Improvements Applied:**
- ✅ **Feature Normalization**: StandardScaler for zero mean and unit variance
- ✅ **Class Weighting**: Balanced class weights to handle class imbalance
- ✅ **Adaptive Learning Rate**: Exponential decay for better convergence
- ✅ **Xavier Initialization**: Better weight initialization
- ✅ **Increased Iterations**: Max iterations increased to 5000

**Analysis:**
- ✅ Good performance on both classes (82.98% and 77.41%)
- ✅ Balanced predictions (no strong bias)
- ✅ Excellent generalization (train-test gap: 0.33%)
- ✅ Successfully converged within max iterations

### Key Insights

1. **Logistic Regression achieves better overall accuracy** (80.27% vs 75.22%)
   - Improved from 59.29% to 80.27% with feature normalization and class weighting
   - More balanced performance across both classes (82.98% and 77.41%)
   - Better generalization with proper preprocessing

2. **Naive Bayes provides fast and stable performance** (75.22%)
   - Extremely fast training (< 0.001 seconds)
   - Excellent performance on digit 7 (91.83%)
   - Moderate performance on digit 8 (57.70%)
   - No preprocessing required

3. **Feature separability is moderate**
   - 2D features provide reasonable separation between classes
   - Some overlap exists in the feature space
   - Feature normalization significantly improves Logistic Regression performance

4. **Generative vs. Discriminative trade-off**
   - **Generative (Naive Bayes)**: Models data distribution, fast and interpretable, works well with limited features
   - **Discriminative (Logistic Regression)**: Directly models decision boundary, benefits from feature preprocessing, achieves higher accuracy with proper tuning

---

### Visualizations

The project generates comprehensive visualizations saved in `results/figures/`:

1. **Feature Distribution** (`feature_distribution.png`)
   - 2D scatter plot of training and test data
   - Shows feature space and class separation

2. **Naive Bayes Confusion Matrix** (`nb_confusion_matrix_binary.png`)
   - Classification performance breakdown
   - True vs. predicted labels

3. **Naive Bayes Gaussian Distributions** (`nb_gaussian_distributions.png`)
   - 2D Gaussian contours for each class
   - Decision boundary visualization
   - Mean vectors and distribution shapes

4. **Logistic Regression Confusion Matrix** (`lr_confusion_matrix_binary.png`)
   - Classification performance breakdown

5. **Logistic Regression Decision Boundary** (`lr_decision_boundary.png`)
   - Linear decision boundary in 2D feature space
   - Data points colored by class

6. **Log-Likelihood History** (`lr_loglikelihood_history.png`)
   - Convergence curve for gradient ascent
   - Shows optimization progress

### Expected Results

When you run the project, you should expect results similar to:

**Naive Bayes (2D Gaussian):**
- Training Accuracy: ~75%
- Test Accuracy: ~75%
- Digit 7 Accuracy: ~92%
- Digit 8 Accuracy: ~58%

**Binary Logistic Regression (Gradient Ascent):**
- Training Accuracy: ~80%
- Test Accuracy: ~80%
- Digit 7 Accuracy: ~83%
- Digit 8 Accuracy: ~77%

*Note: Exact values may vary slightly due to random initialization or data shuffling. Results shown are after applying feature normalization, class weighting, and improved hyperparameters.*

---

## 📚 Documentation

The codebase includes comprehensive inline documentation with:
- Mathematical formulations and explanations
- Detailed comments explaining each algorithm step
- Parameter descriptions and usage examples
- Implementation details for all major components

---

## ✅ Requirements Met

This project fulfills all specified requirements:

- ✅ **Binary Classification**: Only digits 7 and 8 from MNIST dataset
- ✅ **Feature Extraction**: Mean and standard deviation of pixel values
- ✅ **2D Normal Distribution**: Assumes features are drawn from 2D normal distribution
- ✅ **Parameter Estimation**: MLE for 2D Gaussian distributions for each digit
- ✅ **Naive Bayes Classification**: Uses estimated distributions for classification
- ✅ **Logistic Regression**: Custom implementation using gradient ascent (no sklearn for boundary computation)
- ✅ **Accuracy Reporting**: Reports classification accuracy for both "7" and "8" separately
- ✅ **Comprehensive Results**: Detailed parameter estimates, confusion matrices, and visualizations

---

## 🎓 Technical Highlights

### Algorithm Implementation

- **Maximum Likelihood Estimation (MLE)**: Implemented for 2D Gaussian parameter estimation
- **Gradient Ascent**: Custom implementation for maximizing log-likelihood in Logistic Regression
- **Numerical Stability**: Log-space computations, Laplace smoothing, and overflow prevention
- **Full Covariance Matrices**: Captures feature correlations, not just variances

### Code Quality

- **Modular Design**: Clean separation of concerns (data loading, feature extraction, models, visualization)
- **Comprehensive Documentation**: Extensive inline comments with mathematical explanations
- **Type Hints**: Clear function signatures and parameter descriptions
- **Error Handling**: Robust data loading with fallback mechanisms

### Visualization

- **Decision Boundaries**: Visual representation of classification regions
- **Gaussian Contours**: 2D probability density visualization
- **Confusion Matrices**: Detailed performance breakdown
- **Convergence Curves**: Optimization progress tracking

---

## 🔮 Future Improvements

Potential enhancements for future work:

1. **Feature Engineering**
   - Try additional features (spatial features, histogram, PCA components)
   - Feature selection and dimensionality reduction techniques

2. **Model Improvements**
   - Hyperparameter tuning (learning rate, iterations, regularization)
   - Class weighting for Logistic Regression to address bias
   - Ensemble methods combining both models

3. **Evaluation**
   - Cross-validation for better hyperparameter selection
   - Additional metrics (F1-score, precision, recall, ROC curves)
   - Statistical significance testing

4. **Advanced Techniques**
   - Regularization (L1/L2) for Logistic Regression
   - Non-parametric density estimation (KDE)
   - Deep learning approaches for comparison

5. **Scalability**
   - Stochastic gradient ascent for large datasets
   - Online learning algorithms
   - Distributed training support

---

## 📝 Notes

- **Dataset Download**: The MNIST dataset is automatically downloaded on first run from reliable sources with fallback options
- **Training Speed**: Training is very fast (< 1 second) due to the small feature space (2 features) and efficient implementation
- **Dependencies**: Uses `scipy` for multivariate normal distribution in Naive Bayes, but all gradient computations for Logistic Regression are implemented from scratch
- **Reproducibility**: Results may vary slightly due to random initialization, but overall performance should be consistent
- **Memory Usage**: Low memory footprint due to 2D feature space and efficient NumPy operations

---

## 👤 Author

**Yuntao(Kevin) Tan**

- **Course**: CSE 575 Statistical Machine Learning
- **Institution**: Arizona State University
- **Project**: Density Estimation and Classification

---

## 📄 License

This project is created for educational purposes as part of the CSE 575 Statistical Machine Learning course at Arizona State University.

---

## 🙏 Acknowledgments

- **MNIST Dataset**: Yann LeCun, Corinna Cortes, and Christopher Burges
- **Course**: CSE 575 Statistical Machine Learning, Arizona State University
- **Libraries**: NumPy, SciPy, Matplotlib, Seaborn, scikit-learn

---

## 📖 References

### Academic Papers and Books

1. **LeCun, Y., Cortes, C., & Burges, C. J. C. (1998)**. The MNIST database of handwritten digits. *http://yann.lecun.com/exdb/mnist/*

2. **Bishop, C. M. (2006)**. *Pattern Recognition and Machine Learning*. Springer.  
   - Chapter 4: Linear Models for Classification (Logistic Regression)
   - Chapter 2: Probability Distributions (Gaussian distributions)

3. **Murphy, K. P. (2012)**. *Machine Learning: A Probabilistic Perspective*. MIT Press.  
   - Chapter 8: Logistic Regression
   - Chapter 3: Generative Models for Discrete Data (Naive Bayes)

4. **Hastie, T., Tibshirani, R., & Friedman, J. (2009)**. *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*. Springer.  
   - Chapter 4: Linear Methods for Classification
   - Chapter 6: Kernel Smoothing Methods

### Online Resources

5. **scikit-learn Documentation**:  
   - [Logistic Regression](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)
   - [Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html)
   - [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)

6. **NumPy Documentation**:  
   - [NumPy User Guide](https://numpy.org/doc/stable/user/index.html)

7. **SciPy Documentation**:  
   - [Multivariate Normal Distribution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.multivariate_normal.html)

### Related Projects and Tutorials

8. **Gradient Ascent Implementation**:  
   - Understanding gradient ascent vs. gradient descent for maximum likelihood estimation

9. **Feature Engineering**:  
   - Feature normalization and standardization techniques
   - Dimensionality reduction methods

10. **Class Imbalance Handling**:  
    - Class weighting strategies
    - Balanced sampling techniques

### Mathematical Foundations

11. **Maximum Likelihood Estimation (MLE)**:  
    - Parameter estimation for Gaussian distributions
    - MLE properties and asymptotic behavior

12. **Bayes' Theorem**:  
    - Posterior probability computation
    - Prior and likelihood in classification

13. **Optimization**:  
    - Gradient ascent/descent algorithms
    - Learning rate scheduling
    - Convergence criteria

---

**⭐ If you find this project helpful, please consider giving it a star!**
