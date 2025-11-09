"""
Naive Bayes Classifier with 2D Gaussian Density Estimation
CSE 575 Statistical Machine Learning - Project 1
Author: Yuntao(Kevin) Tan

Implements Naive Bayes for binary classification (digits 7 and 8)
using 2D normal distribution (multivariate Gaussian).

Mathematical Background:
------------------------
For binary classification with 2D features, we model each class as a 2D Gaussian:
    P(x|y=c) ~ N(μ_c, Σ_c)
    
where:
    - μ_c is the 2D mean vector for class c
    - Σ_c is the 2x2 covariance matrix for class c

Using Maximum Likelihood Estimation (MLE):
    - Mean: μ_c = (1/N_c) * Σ(x_i) for all x_i in class c
    - Covariance: Σ_c = (1/N_c) * Σ((x_i - μ_c)(x_i - μ_c)^T)

For prediction, we use Bayes' theorem:
    P(y=c|x) = P(x|y=c) * P(y=c) / P(x)
    
We compute log probabilities for numerical stability:
    log P(y=c|x) = log P(x|y=c) + log P(y=c) - log P(x)
    
Since P(x) is the same for all classes, we can ignore it and predict:
    y_pred = argmax_c [log P(x|y=c) + log P(y=c)]
"""

import numpy as np
from scipy.stats import multivariate_normal
import pickle


class NaiveBayes2D:
    """
    Naive Bayes Classifier for binary classification using 2D Gaussian distribution.
    Assumes features are independent (diagonal covariance matrix).
    """
    
    def __init__(self, use_laplace_smoothing=True, alpha=1e-6):
        """
        Initialize Naive Bayes Classifier.
        
        Parameters:
        -----------
        use_laplace_smoothing : bool
            Whether to use Laplace smoothing for covariance estimation
        alpha : float
            Smoothing parameter for covariance (prevents numerical issues)
        """
        self.use_laplace_smoothing = use_laplace_smoothing
        self.alpha = alpha
        self.classes = None
        self.class_priors = None
        self.means = None  # Shape: (n_classes, 2)
        self.covariances = None  # Shape: (n_classes, 2, 2) - full covariance matrices
        self.n_classes = None
        
    def fit(self, X, y):
        """
        Train the Naive Bayes classifier.
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, 2)
            Training data with 2 features [mean, std]
        y : numpy array, shape (n_samples,)
            Training labels (should be 7 and 8)
        """
        # Get unique classes and ensure we have exactly 2 classes
        self.classes = np.unique(y)
        self.n_classes = len(self.classes)
        
        if self.n_classes != 2:
            raise ValueError(f"Expected 2 classes, got {self.n_classes}")
        
        # Initialize arrays to store parameters
        self.class_priors = np.zeros(self.n_classes)
        self.means = np.zeros((self.n_classes, 2))
        self.covariances = np.zeros((self.n_classes, 2, 2))
        
        # Estimate parameters for each class
        for i, c in enumerate(self.classes):
            # Get samples belonging to this class
            X_class = X[y == c]
            n_class_samples = len(X_class)
            
            # Estimate class prior (P(y=c))
            self.class_priors[i] = n_class_samples / len(y)
            
            # Estimate mean for 2D distribution using MLE
            # Formula: μ = (1/N) * Σ(x_i) where N is number of samples in class
            # This gives us the 2D mean vector [mean_feature1, mean_feature2]
            self.means[i] = np.mean(X_class, axis=0)
            
            # Estimate covariance matrix for 2D distribution using MLE
            # Formula: Σ = (1/N) * Σ((x_i - μ)(x_i - μ)^T)
            # This gives us a 2x2 covariance matrix capturing:
            #   - Variance of feature 1 (diagonal element [0,0])
            #   - Variance of feature 2 (diagonal element [1,1])
            #   - Covariance between features (off-diagonal elements)
            # Note: We compute full covariance matrix (not just diagonal) to capture
            # any correlation between the two features, even though we assume independence
            cov = np.cov(X_class.T)
            
            if self.use_laplace_smoothing:
                # Add small value to diagonal to prevent singular matrix
                cov = cov + np.eye(2) * self.alpha
            else:
                # Ensure minimum variance on diagonal
                np.fill_diagonal(cov, np.maximum(np.diag(cov), self.alpha))
            
            self.covariances[i] = cov
        
        print(f"Naive Bayes 2D training completed:")
        print(f"  Classes: {self.classes}")
        print(f"  Class priors: {self.class_priors}")
        print(f"  Mean for class {self.classes[0]}: {self.means[0]}")
        print(f"  Mean for class {self.classes[1]}: {self.means[1]}")
        print(f"  Covariance for class {self.classes[0]}:\n{self.covariances[0]}")
        print(f"  Covariance for class {self.classes[1]}:\n{self.covariances[1]}")
        
    def predict(self, X):
        """
        Predict class labels for input data.
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, 2)
            Input data with 2 features
            
        Returns:
        --------
        predictions : numpy array, shape (n_samples,)
            Predicted class labels
        """
        # Compute log probabilities for each class
        log_probs = np.zeros((X.shape[0], self.n_classes))
        
        for i in range(self.n_classes):
            # Log prior: log P(y=c)
            # This is the prior probability of class c
            log_probs[:, i] = np.log(self.class_priors[i])
            
            # Log likelihood: log P(x|y=c)
            # This is computed using the 2D multivariate normal distribution PDF
            # Formula: log P(x|μ,Σ) = -0.5 * [log|Σ| + (x-μ)^T * Σ^(-1) * (x-μ) + d*log(2π)]
            # where d=2 is the dimensionality
            try:
                # Use scipy's multivariate_normal.logpdf for numerical stability
                # This computes the log probability density for each sample
                log_likelihood = multivariate_normal.logpdf(
                    X, 
                    mean=self.means[i],  # 2D mean vector
                    cov=self.covariances[i]  # 2x2 covariance matrix
                )
                log_probs[:, i] += log_likelihood
            except:
                # Fallback: if covariance is singular, use diagonal approximation
                var = np.diag(self.covariances[i])
                log_likelihood = np.sum(
                    -0.5 * np.log(2 * np.pi * var) - 
                    0.5 * ((X - self.means[i]) ** 2) / var,
                    axis=1
                )
                log_probs[:, i] += log_likelihood
        
        # Predict class with highest log probability
        predictions = self.classes[np.argmax(log_probs, axis=1)]
        
        return predictions
    
    def predict_proba(self, X):
        """
        Predict class probabilities for input data.
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, 2)
            Input data with 2 features
            
        Returns:
        --------
        probabilities : numpy array, shape (n_samples, n_classes)
            Class probabilities
        """
        # Compute log probabilities for each class
        log_probs = np.zeros((X.shape[0], self.n_classes))
        
        for i in range(self.n_classes):
            # Log prior
            log_probs[:, i] = np.log(self.class_priors[i])
            
            # Log likelihood using multivariate normal distribution
            try:
                log_likelihood = multivariate_normal.logpdf(
                    X, 
                    mean=self.means[i], 
                    cov=self.covariances[i]
                )
                log_probs[:, i] += log_likelihood
            except:
                # Fallback: if covariance is singular, use diagonal approximation
                var = np.diag(self.covariances[i])
                log_likelihood = np.sum(
                    -0.5 * np.log(2 * np.pi * var) - 
                    0.5 * ((X - self.means[i]) ** 2) / var,
                    axis=1
                )
                log_probs[:, i] += log_likelihood
        
        # Convert log probabilities to probabilities using log-sum-exp trick
        # Subtract max for numerical stability
        log_probs_max = np.max(log_probs, axis=1, keepdims=True)
        exp_log_probs = np.exp(log_probs - log_probs_max)
        probabilities = exp_log_probs / np.sum(exp_log_probs, axis=1, keepdims=True)
        
        return probabilities
    
    def save_model(self, filepath):
        """Save the fitted model to a file."""
        model_data = {
            'classes': self.classes,
            'class_priors': self.class_priors,
            'means': self.means,
            'covariances': self.covariances,
            'use_laplace_smoothing': self.use_laplace_smoothing,
            'alpha': self.alpha
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a fitted model from a file."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        self.classes = model_data['classes']
        self.class_priors = model_data['class_priors']
        self.means = model_data['means']
        self.covariances = model_data['covariances']
        self.use_laplace_smoothing = model_data.get('use_laplace_smoothing', True)
        self.alpha = model_data.get('alpha', 1e-6)
        self.n_classes = len(self.classes)
        print(f"Model loaded from {filepath}")

