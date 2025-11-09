"""
Simple Feature Extraction for MNIST Digits 7 and 8
CSE 575 Statistical Machine Learning - Project 1
Author: Yuntao(Kevin) Tan

Extracts two features from each MNIST image:
1. Average (mean) of all pixel values in the image
2. Standard deviation of all pixel values in the image

Mathematical Formulation:
------------------------
For an image with n pixels (n=784 for MNIST 28x28 images):
    Feature 1 (Mean):    μ = (1/n) * Σ(x_i)  where x_i are pixel values
    Feature 2 (Std):     σ = sqrt((1/n) * Σ(x_i - μ)^2)

These two features capture:
- Mean: Overall brightness/intensity of the image
- Std: Variability/contrast in pixel values

The assumption is that these two features are independent and each image
(represented as a 2D feature vector [μ, σ]) is drawn from a 2D normal distribution.
"""

import numpy as np


def extract_features(X):
    """
    Extract two features from MNIST images:
    1. Average of all pixel values
    2. Standard deviation of all pixel values
    
    Parameters:
    -----------
    X : numpy array, shape (n_samples, n_features)
        Input images (flattened)
        
    Returns:
    --------
    features : numpy array, shape (n_samples, 2)
        Extracted features [mean, std]
    """
    # Feature 1: Calculate mean (average) of all pixel values for each image
    # Formula: μ = (1/n) * Σ(x_i) where n is the number of pixels (784 for MNIST)
    # This gives us a scalar value for each image representing its average brightness
    mean_feature = np.mean(X, axis=1)
    
    # Feature 2: Calculate standard deviation of all pixel values for each image
    # Formula: σ = sqrt((1/n) * Σ(x_i - μ)^2)
    # This gives us a scalar value for each image representing pixel value variability
    # Higher std indicates more contrast/variation in the image
    std_feature = np.std(X, axis=1)
    
    # Stack features horizontally to create a 2D feature matrix
    # Each row represents one image with features [mean, std]
    # Result shape: (n_samples, 2)
    features = np.column_stack([mean_feature, std_feature])
    
    return features

