"""
Main script for Density Estimation and Classification Project
CSE 575 Statistical Machine Learning - Project 1
Author: Yuntao(Kevin) Tan

This script implements the required project specifications:
- Binary classification for digits 7 and 8 only
- Feature extraction: mean and std of pixel values
- 2D Gaussian density estimation for Naive Bayes
- Binary Logistic Regression with gradient ascent
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import time
import os

from data_loader import load_mnist
from feature_extraction_simple import extract_features
from naive_bayes_2d import NaiveBayes2D
from logistic_regression_binary import BinaryLogisticRegression


def filter_digits(X, y, digits=[7, 8]):
    """
    Filter dataset to include only specified digits.
    
    Parameters:
    -----------
    X : numpy array
        Input data
    y : numpy array
        Labels
    digits : list
        List of digits to keep
        
    Returns:
    --------
    X_filtered : numpy array
        Filtered input data
    y_filtered : numpy array
        Filtered labels
    """
    mask = np.isin(y, digits)
    return X[mask], y[mask]


def plot_decision_boundary(X, y, model, title, save_path=None):
    """
    Plot decision boundary for binary logistic regression.
    
    Parameters:
    -----------
    X : numpy array, shape (n_samples, 2)
        Feature data
    y : numpy array
        Labels
    model : object
        Trained logistic regression model
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    """
    # Create a mesh grid for plotting decision boundary
    x1_min, x1_max = X[:, 0].min() - 0.01, X[:, 0].max() + 0.01
    x2_min, x2_max = X[:, 1].min() - 0.01, X[:, 1].max() + 0.01
    xx1, xx2 = np.meshgrid(np.linspace(x1_min, x1_max, 200),
                           np.linspace(x2_min, x2_max, 200))
    
    # Predict probabilities for mesh points
    mesh_points = np.c_[xx1.ravel(), xx2.ravel()]
    Z = model.predict_proba(mesh_points)[:, 1]
    Z = Z.reshape(xx1.shape)
    
    # Plot
    plt.figure(figsize=(10, 8))
    
    # Plot decision boundary (contour at 0.5 probability)
    plt.contour(xx1, xx2, Z, levels=[0.5], colors='black', linewidths=2, linestyles='--')
    plt.contourf(xx1, xx2, Z, levels=50, alpha=0.3, cmap='RdYlBu')
    
    # Plot data points
    for digit in [7, 8]:
        mask = y == digit
        plt.scatter(X[mask, 0], X[mask, 1], label=f'Digit {digit}', 
                   alpha=0.6, s=30, edgecolors='black', linewidths=0.5)
    
    plt.xlabel('Feature 1: Mean of Pixel Values', fontsize=12)
    plt.ylabel('Feature 2: Std of Pixel Values', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.colorbar(label='Probability of Class 1', shrink=0.8)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Decision boundary plot saved to {save_path}")
    plt.close()


def plot_gaussian_distributions(X, y, nb_model, title, save_path=None):
    """
    Plot 2D Gaussian distributions for Naive Bayes model.
    
    Parameters:
    -----------
    X : numpy array, shape (n_samples, 2)
        Feature data
    y : numpy array
        Labels
    nb_model : NaiveBayes2D
        Trained Naive Bayes model
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    """
    from scipy.stats import multivariate_normal
    
    # Create a mesh grid
    x1_min, x1_max = X[:, 0].min() - 0.01, X[:, 0].max() + 0.01
    x2_min, x2_max = X[:, 1].min() - 0.01, X[:, 1].max() + 0.01
    xx1, xx2 = np.meshgrid(np.linspace(x1_min, x1_max, 200),
                           np.linspace(x2_min, x2_max, 200))
    mesh_points = np.c_[xx1.ravel(), xx2.ravel()]
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot data points
    for digit in [7, 8]:
        mask = y == digit
        axes[0].scatter(X[mask, 0], X[mask, 1], label=f'Digit {digit}', 
                       alpha=0.5, s=20, edgecolors='black', linewidths=0.3)
    
    # Plot Gaussian contours for each class
    colors = ['blue', 'red']
    for i, c in enumerate(nb_model.classes):
        # Compute probability density
        try:
            pdf = multivariate_normal.pdf(mesh_points, 
                                         mean=nb_model.means[i], 
                                         cov=nb_model.covariances[i])
            pdf = pdf.reshape(xx1.shape)
            
            # Plot contours
            contour = axes[0].contour(xx1, xx2, pdf, levels=5, 
                                     colors=colors[i], alpha=0.6, linewidths=1.5)
            axes[0].clabel(contour, inline=True, fontsize=8)
            
            # Plot mean
            axes[0].plot(nb_model.means[i][0], nb_model.means[i][1], 
                        'o', color=colors[i], markersize=10, 
                        label=f'Mean digit {c}', markeredgecolor='black', 
                        markeredgewidth=1.5)
        except:
            pass
    
    axes[0].set_xlabel('Feature 1: Mean of Pixel Values', fontsize=11)
    axes[0].set_ylabel('Feature 2: Std of Pixel Values', fontsize=11)
    axes[0].set_title('2D Gaussian Distributions (Naive Bayes)', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=10, loc='upper left')
    axes[0].grid(True, alpha=0.3)
    
    # Plot decision boundary (where P(y=7|x) = P(y=8|x))
    prob_class_0 = np.zeros(mesh_points.shape[0])
    prob_class_1 = np.zeros(mesh_points.shape[0])
    
    for i in range(len(nb_model.classes)):
        try:
            log_prob = multivariate_normal.logpdf(mesh_points,
                                                  mean=nb_model.means[i],
                                                  cov=nb_model.covariances[i])
            log_prob += np.log(nb_model.class_priors[i])
            if i == 0:
                prob_class_0 = log_prob
            else:
                prob_class_1 = log_prob
        except:
            pass
    
    # Decision boundary where log P(y=7|x) = log P(y=8|x)
    decision = (prob_class_0 - prob_class_1).reshape(xx1.shape)
    
    # Plot decision boundary
    for digit in [7, 8]:
        mask = y == digit
        axes[1].scatter(X[mask, 0], X[mask, 1], label=f'Digit {digit}', 
                       alpha=0.5, s=20, edgecolors='black', linewidths=0.3)
    
    contour_fill = axes[1].contourf(xx1, xx2, decision, levels=50, alpha=0.3, cmap='RdYlBu')
    contour_line = axes[1].contour(xx1, xx2, decision, levels=[0], colors='black', 
                                   linewidths=2, linestyles='--')
    # Add label manually for legend
    axes[1].plot([], [], color='black', linestyle='--', linewidth=2, label='Decision Boundary')
    axes[1].set_xlabel('Feature 1: Mean of Pixel Values', fontsize=11)
    axes[1].set_ylabel('Feature 2: Std of Pixel Values', fontsize=11)
    axes[1].set_title('Naive Bayes Decision Boundary', fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    plt.colorbar(contour_fill, ax=axes[1], label='log P(y=7|x) - log P(y=8|x)', shrink=0.8)
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Gaussian distributions plot saved to {save_path}")
    plt.close()


def plot_feature_distribution(X_train, y_train, X_test, y_test, save_path=None):
    """
    Plot 2D feature distribution for training and test data.
    
    Parameters:
    -----------
    X_train : numpy array, shape (n_samples, 2)
        Training features [mean, std]
    y_train : numpy array
        Training labels
    X_test : numpy array, shape (n_samples, 2)
        Test features [mean, std]
    y_test : numpy array
        Test labels
    save_path : str, optional
        Path to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot training data
    for digit in [7, 8]:
        mask = y_train == digit
        axes[0].scatter(X_train[mask, 0], X_train[mask, 1], 
                       label=f'Digit {digit}', alpha=0.6, s=20)
    axes[0].set_xlabel('Feature 1: Mean of Pixel Values')
    axes[0].set_ylabel('Feature 2: Std of Pixel Values')
    axes[0].set_title('Training Data Feature Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot test data
    for digit in [7, 8]:
        mask = y_test == digit
        axes[1].scatter(X_test[mask, 0], X_test[mask, 1], 
                       label=f'Digit {digit}', alpha=0.6, s=20)
    axes[1].set_xlabel('Feature 1: Mean of Pixel Values')
    axes[1].set_ylabel('Feature 2: Std of Pixel Values')
    axes[1].set_title('Test Data Feature Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature distribution plot saved to {save_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, classes, title, save_path=None):
    """
    Plot confusion matrix.
    
    Parameters:
    -----------
    y_true : numpy array
        True labels
    y_pred : numpy array
        Predicted labels
    classes : array-like
        Class labels
    title : str
        Plot title
    save_path : str, optional
        Path to save the figure
    """
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    plt.close()


def evaluate_binary_classification(model, X_train, y_train, X_test, y_test, model_name):
    """
    Evaluate binary classification model.
    
    Parameters:
    -----------
    model : object
        Trained model with predict method
    X_train : numpy array
        Training features
    y_train : numpy array
        Training labels
    X_test : numpy array
        Test features
    y_test : numpy array
        Test labels
    model_name : str
        Name of the model
        
    Returns:
    --------
    results : dict
        Dictionary containing evaluation results
    """
    print(f"\n{'='*60}")
    print(f"Evaluating {model_name}")
    print(f"{'='*60}")
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Accuracies
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Classification report
    print(f"\nTest Set Classification Report:")
    print(classification_report(y_test, y_test_pred, labels=[7, 8]))
    
    # Per-class accuracy
    for digit in [7, 8]:
        mask = y_test == digit
        if np.sum(mask) > 0:
            digit_accuracy = accuracy_score(y_test[mask], y_test_pred[mask])
            print(f"  Accuracy for digit {digit}: {digit_accuracy:.4f} "
                  f"({np.sum(mask)} samples)")
    
    results = {
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'y_train_pred': y_train_pred,
        'y_test_pred': y_test_pred
    }
    
    return results


def main():
    """
    Main function to run experiments according to project requirements.
    """
    print("="*60)
    print("Density Estimation and Classification Project")
    print("CSE 575 Statistical Machine Learning")
    print("Author: Yuntao(Kevin) Tan")
    print("="*60)
    
    # Create output directory
    os.makedirs('results', exist_ok=True)
    os.makedirs('results/figures', exist_ok=True)
    
    # Load MNIST dataset
    print("\nLoading MNIST dataset...")
    X_train_full, y_train_full, X_test_full, y_test_full = load_mnist()
    
    # Filter to only digits 7 and 8
    print("\nFiltering to digits 7 and 8 only...")
    X_train, y_train = filter_digits(X_train_full, y_train_full, digits=[7, 8])
    X_test, y_test = filter_digits(X_test_full, y_test_full, digits=[7, 8])
    
    print(f"Training set: {len(X_train)} samples")
    print(f"  - Digit 7: {np.sum(y_train == 7)} samples")
    print(f"  - Digit 8: {np.sum(y_train == 8)} samples")
    print(f"Test set: {len(X_test)} samples")
    print(f"  - Digit 7: {np.sum(y_test == 7)} samples")
    print(f"  - Digit 8: {np.sum(y_test == 8)} samples")
    
    # Extract features: mean and std of pixel values
    print("\n" + "="*60)
    print("Feature Extraction")
    print("="*60)
    print("Extracting features: mean and std of pixel values...")
    
    X_train_features = extract_features(X_train)
    X_test_features = extract_features(X_test)
    
    # Feature normalization (standardization) for better performance
    # This helps Logistic Regression converge better
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_features_scaled = scaler.fit_transform(X_train_features)
    X_test_features_scaled = scaler.transform(X_test_features)
    
    print("Features normalized using StandardScaler (zero mean, unit variance)")
    
    print(f"Feature extraction completed:")
    print(f"  Training features shape: {X_train_features.shape}")
    print(f"  Test features shape: {X_test_features.shape}")
    print(f"  Feature 1: Mean of pixel values")
    print(f"  Feature 2: Standard deviation of pixel values")
    
    # Print feature statistics
    print(f"\nFeature Statistics (Training Set):")
    for digit in [7, 8]:
        mask = y_train == digit
        mean_feat = X_train_features[mask, 0]
        std_feat = X_train_features[mask, 1]
        print(f"  Digit {digit}:")
        print(f"    Feature 1 (Mean): min={mean_feat.min():.4f}, max={mean_feat.max():.4f}, "
              f"avg={mean_feat.mean():.4f}, std={mean_feat.std():.4f}")
        print(f"    Feature 2 (Std):  min={std_feat.min():.4f}, max={std_feat.max():.4f}, "
              f"avg={std_feat.mean():.4f}, std={std_feat.std():.4f}")
    
    # Plot feature distribution (using original features for visualization)
    plot_feature_distribution(X_train_features, y_train, 
                             X_test_features, y_test,
                             save_path='results/figures/feature_distribution.png')
    
    # Experiment 1: Naive Bayes with 2D Gaussian
    print("\n" + "="*60)
    print("Experiment 1: Naive Bayes with 2D Gaussian Density Estimation")
    print("="*60)
    
    nb_model = NaiveBayes2D(use_laplace_smoothing=True, alpha=1e-6)
    
    start_time = time.time()
    nb_model.fit(X_train_features, y_train)
    training_time_nb = time.time() - start_time
    
    print(f"\nTraining time: {training_time_nb:.4f} seconds")
    
    # Print detailed parameter information
    print(f"\nEstimated Parameters:")
    print(f"  Class Priors:")
    for i, c in enumerate(nb_model.classes):
        print(f"    P(y={c}) = {nb_model.class_priors[i]:.6f}")
    print(f"  Mean Vectors (2D):")
    for i, c in enumerate(nb_model.classes):
        print(f"    μ_{c} = [{nb_model.means[i][0]:.6f}, {nb_model.means[i][1]:.6f}]")
    print(f"  Covariance Matrices (2x2):")
    for i, c in enumerate(nb_model.classes):
        print(f"    Σ_{c} =")
        print(f"      [{nb_model.covariances[i][0,0]:.6f}, {nb_model.covariances[i][0,1]:.6f}]")
        print(f"      [{nb_model.covariances[i][1,0]:.6f}, {nb_model.covariances[i][1,1]:.6f}]")
        det = np.linalg.det(nb_model.covariances[i])
        print(f"      Determinant: {det:.8f}")
    
    # Evaluate Naive Bayes
    nb_results = evaluate_binary_classification(
        nb_model, X_train_features, y_train, 
        X_test_features, y_test, "Naive Bayes")
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, nb_results['y_test_pred'],
                         [7, 8],
                         'Naive Bayes - Confusion Matrix',
                         save_path='results/figures/nb_confusion_matrix_binary.png')
    
    # Plot Gaussian distributions and decision boundary
    plot_gaussian_distributions(X_test_features, y_test, nb_model,
                               'Naive Bayes - 2D Gaussian Distributions',
                               save_path='results/figures/nb_gaussian_distributions.png')
    
    # Save model
    nb_model.save_model('results/nb_model_2d.pkl')
    
    # Experiment 2: Binary Logistic Regression with Gradient Ascent
    print("\n" + "="*60)
    print("Experiment 2: Binary Logistic Regression (Gradient Ascent)")
    print("="*60)
    
    # Use normalized features and class weighting for better performance
    lr_model = BinaryLogisticRegression(
        learning_rate=0.01, 
        max_iter=5000, 
        verbose=True,
        class_weight='balanced',  # Handle class imbalance
        use_adaptive_lr=True  # Adaptive learning rate
    )
    
    start_time = time.time()
    lr_model.fit(X_train_features_scaled, y_train)  # Use scaled features
    training_time_lr = time.time() - start_time
    
    print(f"\nTraining time: {training_time_lr:.4f} seconds")
    
    # Print detailed parameter information
    print(f"\nLearned Parameters:")
    print(f"  Weights (w): [{lr_model.weights[0]:.6f}, {lr_model.weights[1]:.6f}]")
    print(f"  Bias (b): {lr_model.bias:.6f}")
    print(f"  Decision boundary: {lr_model.weights[0]:.6f} * x1 + "
          f"{lr_model.weights[1]:.6f} * x2 + {lr_model.bias:.6f} = 0")
    print(f"  Final log-likelihood: {lr_model.log_likelihood_history[-1]:.6f}")
    print(f"  Convergence: {'Yes' if len(lr_model.log_likelihood_history) < lr_model.max_iter else 'No (max iterations reached)'}")
    
    # Evaluate Logistic Regression (use scaled features)
    lr_results = evaluate_binary_classification(
        lr_model, X_train_features_scaled, y_train,
        X_test_features_scaled, y_test, "Binary Logistic Regression")
    
    # Plot confusion matrix
    plot_confusion_matrix(y_test, lr_results['y_test_pred'],
                         [7, 8],
                         'Binary Logistic Regression - Confusion Matrix',
                         save_path='results/figures/lr_confusion_matrix_binary.png')
    
    # Plot decision boundary (using scaled features)
    plot_decision_boundary(X_test_features_scaled, y_test, lr_model,
                          'Binary Logistic Regression - Decision Boundary',
                          save_path='results/figures/lr_decision_boundary.png')
    
    # Plot log-likelihood history
    if len(lr_model.log_likelihood_history) > 0:
        plt.figure(figsize=(10, 6))
        plt.plot(lr_model.log_likelihood_history, linewidth=2)
        plt.xlabel('Iteration')
        plt.ylabel('Log-Likelihood')
        plt.title('Binary Logistic Regression - Log-Likelihood History (Gradient Ascent)')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('results/figures/lr_loglikelihood_history.png', dpi=300, bbox_inches='tight')
        print("Log-likelihood history saved to results/figures/lr_loglikelihood_history.png")
        plt.close()
    
    # Save model
    lr_model.save_model('results/lr_model_binary.pkl')
    
    # Detailed Analysis
    print("\n" + "="*60)
    print("Detailed Analysis")
    print("="*60)
    
    # Confusion matrix analysis
    print("\nNaive Bayes Confusion Matrix Analysis:")
    cm_nb = confusion_matrix(y_test, nb_results['y_test_pred'], labels=[7, 8])
    print(f"  True Negatives (7→7): {cm_nb[0,0]}")
    print(f"  False Positives (7→8): {cm_nb[0,1]}")
    print(f"  False Negatives (8→7): {cm_nb[1,0]}")
    print(f"  True Positives (8→8): {cm_nb[1,1]}")
    
    print("\nLogistic Regression Confusion Matrix Analysis:")
    cm_lr = confusion_matrix(y_test, lr_results['y_test_pred'], labels=[7, 8])
    print(f"  True Negatives (7→7): {cm_lr[0,0]}")
    print(f"  False Positives (7→8): {cm_lr[0,1]}")
    print(f"  False Negatives (8→7): {cm_lr[1,0]}")
    print(f"  True Positives (8→8): {cm_lr[1,1]}")
    
    # Comparison Summary
    print("\n" + "="*60)
    print("Comparison Summary")
    print("="*60)
    print(f"{'Model':<35} {'Train Acc':<15} {'Test Acc':<15} {'Time (s)':<15}")
    print("-"*80)
    print(f"{'Naive Bayes (2D Gaussian)':<35} {nb_results['train_accuracy']:<15.4f} "
          f"{nb_results['test_accuracy']:<15.4f} {training_time_nb:<15.4f}")
    print(f"{'Binary Logistic Regression':<35} {lr_results['train_accuracy']:<15.4f} "
          f"{lr_results['test_accuracy']:<15.4f} {training_time_lr:<15.4f}")
    print("="*60)
    
    # Performance insights
    print("\nPerformance Insights:")
    print(f"  - Naive Bayes performs {'better' if nb_results['test_accuracy'] > lr_results['test_accuracy'] else 'worse'} "
          f"than Logistic Regression (difference: {abs(nb_results['test_accuracy'] - lr_results['test_accuracy']):.4f})")
    print(f"  - Naive Bayes is {'faster' if training_time_nb < training_time_lr else 'slower'} "
          f"by {abs(training_time_nb - training_time_lr):.4f} seconds")
    print(f"  - Both models show {'good' if abs(nb_results['train_accuracy'] - nb_results['test_accuracy']) < 0.1 else 'some'} "
          f"generalization (train-test gap: {abs(nb_results['train_accuracy'] - nb_results['test_accuracy']):.4f} for NB, "
          f"{abs(lr_results['train_accuracy'] - lr_results['test_accuracy']):.4f} for LR)")
    
    # Save summary to file
    with open('results/summary_required.txt', 'w') as f:
        f.write("Density Estimation and Classification Project\n")
        f.write("CSE 575 Statistical Machine Learning\n")
        f.write("Author: Yuntao(Kevin) Tan\n")
        f.write("="*60 + "\n\n")
        f.write("Experiment Results (Digits 7 and 8 Only)\n")
        f.write("="*60 + "\n\n")
        f.write(f"Training samples: {len(X_train)}\n")
        f.write(f"  - Digit 7: {np.sum(y_train == 7)}\n")
        f.write(f"  - Digit 8: {np.sum(y_train == 8)}\n")
        f.write(f"Test samples: {len(X_test)}\n")
        f.write(f"  - Digit 7: {np.sum(y_test == 7)}\n")
        f.write(f"  - Digit 8: {np.sum(y_test == 8)}\n\n")
        f.write("Feature Extraction:\n")
        f.write(f"  Feature 1: Mean of all pixel values\n")
        f.write(f"  Feature 2: Standard deviation of all pixel values\n\n")
        f.write("Naive Bayes Results (2D Gaussian):\n")
        f.write(f"  Training Accuracy: {nb_results['train_accuracy']:.4f}\n")
        f.write(f"  Test Accuracy: {nb_results['test_accuracy']:.4f}\n")
        for digit in [7, 8]:
            mask = y_test == digit
            if np.sum(mask) > 0:
                digit_accuracy = accuracy_score(y_test[mask], nb_results['y_test_pred'][mask])
                f.write(f"  Test Accuracy for digit {digit}: {digit_accuracy:.4f}\n")
        f.write(f"  Training Time: {training_time_nb:.4f} seconds\n")
        f.write(f"  Estimated Parameters:\n")
        for i, c in enumerate(nb_model.classes):
            f.write(f"    Class {c} - Prior: {nb_model.class_priors[i]:.6f}\n")
            f.write(f"    Class {c} - Mean: [{nb_model.means[i][0]:.6f}, {nb_model.means[i][1]:.6f}]\n")
            f.write(f"    Class {c} - Covariance: [[{nb_model.covariances[i][0,0]:.6f}, {nb_model.covariances[i][0,1]:.6f}], "
                   f"[{nb_model.covariances[i][1,0]:.6f}, {nb_model.covariances[i][1,1]:.6f}]]\n")
        f.write("\n")
        f.write("Binary Logistic Regression Results (Gradient Ascent):\n")
        f.write(f"  Training Accuracy: {lr_results['train_accuracy']:.4f}\n")
        f.write(f"  Test Accuracy: {lr_results['test_accuracy']:.4f}\n")
        for digit in [7, 8]:
            mask = y_test == digit
            if np.sum(mask) > 0:
                digit_accuracy = accuracy_score(y_test[mask], lr_results['y_test_pred'][mask])
                f.write(f"  Test Accuracy for digit {digit}: {digit_accuracy:.4f}\n")
        f.write(f"  Training Time: {training_time_lr:.4f} seconds\n")
        f.write(f"  Learned Parameters:\n")
        f.write(f"    Weights: [{lr_model.weights[0]:.6f}, {lr_model.weights[1]:.6f}]\n")
        f.write(f"    Bias: {lr_model.bias:.6f}\n")
        f.write(f"    Final Log-Likelihood: {lr_model.log_likelihood_history[-1]:.6f}\n")
        f.write(f"    Iterations: {len(lr_model.log_likelihood_history)}\n")
    
    print("\nResults saved to results/ directory")
    print("Experiment completed successfully!")


if __name__ == "__main__":
    main()

