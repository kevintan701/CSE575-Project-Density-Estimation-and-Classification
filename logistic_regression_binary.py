"""
Binary Logistic Regression with Gradient Ascent
CSE 575 Statistical Machine Learning - Project 1
Author: Yuntao(Kevin) Tan

Implements binary logistic regression for digits 7 and 8 classification
using gradient ascent optimization (maximizing log-likelihood).

Mathematical Background:
------------------------
For binary logistic regression, we model:
    P(y=1|x) = σ(w^T * x + b) = 1 / (1 + exp(-(w^T * x + b)))
    
where:
    - σ is the sigmoid function
    - w is the weight vector
    - b is the bias term
    - x is the feature vector

The log-likelihood function is:
    L(w,b) = Σ[y_i * log(σ(w^T * x_i + b)) + (1-y_i) * log(1 - σ(w^T * x_i + b))]

We maximize this using gradient ascent:
    w = w + α * ∇_w L(w,b)
    b = b + α * ∇_b L(w,b)
    
where α is the learning rate and the gradients are:
    ∇_w L = Σ[(y_i - σ(w^T * x_i + b)) * x_i]
    ∇_b L = Σ[(y_i - σ(w^T * x_i + b))]
"""

import numpy as np
import pickle


class BinaryLogisticRegression:
    """
    Binary Logistic Regression classifier using gradient ascent.
    Maximizes log-likelihood instead of minimizing loss.
    """
    
    def __init__(self, learning_rate=0.01, max_iter=5000, tol=1e-6, verbose=True, 
                 class_weight=None, use_adaptive_lr=True):
        """
        Initialize Binary Logistic Regression classifier.
        
        Parameters:
        -----------
        learning_rate : float
            Initial learning rate for gradient ascent
        max_iter : int
            Maximum number of iterations
        tol : float
            Tolerance for convergence
        verbose : bool
            Whether to print training progress
        class_weight : dict or 'balanced', optional
            Weights for classes. If 'balanced', automatically adjust weights
            inversely proportional to class frequencies
        use_adaptive_lr : bool
            Whether to use adaptive learning rate (decay over iterations)
        """
        self.learning_rate = learning_rate
        self.initial_learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.class_weight = class_weight
        self.use_adaptive_lr = use_adaptive_lr
        
        self.weights = None  # Shape: (n_features,)
        self.bias = None  # Scalar
        self.n_features = None
        self.loss_history = []
        self.log_likelihood_history = []
        
    def _sigmoid(self, z):
        """
        Compute sigmoid function.
        
        Parameters:
        -----------
        z : numpy array
            Input values
            
        Returns:
        --------
        sigmoid : numpy array
            Sigmoid values
        """
        # Clip z to prevent overflow
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def _compute_log_likelihood(self, X, y):
        """
        Compute log-likelihood (objective function to maximize).
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, n_features)
            Input data
        y : numpy array, shape (n_samples,)
            Binary labels (0 or 1)
            
        Returns:
        --------
        log_likelihood : float
            Log-likelihood value
        """
        # Compute predictions
        z = X @ self.weights + self.bias
        h = self._sigmoid(z)
        
        # Avoid log(0) by clipping
        h = np.clip(h, 1e-15, 1 - 1e-15)
        
        # Log-likelihood: L(w,b) = Σ[w_i * (y_i * log(h_i) + (1-y_i) * log(1-h_i))]
        # This is the objective function we want to MAXIMIZE (hence gradient ascent)
        # For each sample:
        #   - If y_i = 1: contributes log(h_i) to the likelihood
        #   - If y_i = 0: contributes log(1-h_i) to the likelihood
        # Apply class weights to handle class imbalance
        sample_weights = np.array([self.class_weights[int(yi)] for yi in y])
        log_likelihood = np.sum(sample_weights * (y * np.log(h) + (1 - y) * np.log(1 - h)))
        
        return log_likelihood
    
    def _compute_gradient(self, X, y):
        """
        Compute gradient of log-likelihood with respect to weights and bias.
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, n_features)
            Input data
        y : numpy array, shape (n_samples,)
            Binary labels (0 or 1)
            
        Returns:
        --------
        grad_weights : numpy array, shape (n_features,)
            Gradient with respect to weights
        grad_bias : float
            Gradient with respect to bias
        """
        # Compute predictions
        z = X @ self.weights + self.bias
        h = self._sigmoid(z)
        
        # Gradient of log-likelihood with respect to weights and bias
        # ∇_w L = Σ[w_i * (y_i - h_i) * x_i] = X^T * (w * (y - h))
        # ∇_b L = Σ[w_i * (y_i - h_i)]
        # where h_i = σ(w^T * x_i + b) is the predicted probability
        # and w_i is the class weight for sample i
        # 
        # Note: For gradient ASCENT (maximizing), we ADD the gradient
        # (unlike gradient descent where we subtract)
        error = y - h  # Prediction error: (y_i - h_i) for each sample
        # Apply class weights to gradients
        sample_weights = np.array([self.class_weights[int(yi)] for yi in y])
        weighted_error = sample_weights * error
        grad_weights = X.T @ weighted_error  # Gradient w.r.t. weights: X^T * (w * error)
        grad_bias = np.sum(weighted_error)  # Gradient w.r.t. bias: sum of weighted errors
        
        return grad_weights, grad_bias
    
    def fit(self, X, y):
        """
        Train the binary logistic regression model using gradient ascent.
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, n_features)
            Training data
        y : numpy array, shape (n_samples,)
            Training labels (should be 0 and 1, or 7 and 8)
        """
        # Convert labels to binary (0 and 1) if needed
        unique_labels = np.unique(y)
        if len(unique_labels) != 2:
            raise ValueError(f"Expected 2 classes, got {len(unique_labels)}")
        
        # Map labels to 0 and 1
        label_map = {unique_labels[0]: 0, unique_labels[1]: 1}
        y_binary = np.array([label_map[label] for label in y])
        self.label_map = label_map
        self.inverse_label_map = {v: k for k, v in label_map.items()}
        
        # Compute class weights if needed
        if self.class_weight == 'balanced':
            n_samples = len(y_binary)
            n_classes = 2
            n_samples_class = np.array([np.sum(y_binary == 0), np.sum(y_binary == 1)])
            weights = n_samples / (n_classes * n_samples_class)
            self.class_weights = {0: weights[0], 1: weights[1]}
        elif isinstance(self.class_weight, dict):
            # Map class weights to binary labels
            self.class_weights = {
                0: self.class_weight.get(unique_labels[0], 1.0),
                1: self.class_weight.get(unique_labels[1], 1.0)
            }
        else:
            self.class_weights = {0: 1.0, 1: 1.0}
        
        # Initialize parameters with better initialization (Xavier-like)
        self.n_features = X.shape[1]
        # Xavier initialization: weights from normal distribution with variance 1/n_features
        limit = np.sqrt(1.0 / self.n_features)
        self.weights = np.random.normal(0, limit, self.n_features)
        self.bias = 0.0
        
        # Gradient ascent
        prev_log_likelihood = -np.inf
        
        for iteration in range(self.max_iter):
            # Adaptive learning rate (decay over iterations)
            if self.use_adaptive_lr:
                # Exponential decay: lr = initial_lr * (0.95 ^ iteration)
                current_lr = self.initial_learning_rate * (0.999 ** iteration)
            else:
                current_lr = self.learning_rate
            
            # Compute gradient
            grad_weights, grad_bias = self._compute_gradient(X, y_binary)
            
            # Update parameters (gradient ASCENT - add gradient)
            self.weights += current_lr * grad_weights
            self.bias += current_lr * grad_bias
            
            # Compute log-likelihood
            log_likelihood = self._compute_log_likelihood(X, y_binary)
            self.log_likelihood_history.append(log_likelihood)
            
            # Compute loss (negative log-likelihood) for monitoring
            loss = -log_likelihood
            self.loss_history.append(loss)
            
            # Check convergence
            if abs(log_likelihood - prev_log_likelihood) < self.tol:
                if self.verbose:
                    print(f"Converged at iteration {iteration + 1}")
                break
            
            prev_log_likelihood = log_likelihood
            
            # Print progress
            if self.verbose and (iteration + 1) % 100 == 0:
                print(f"Iteration {iteration + 1}/{self.max_iter}, "
                      f"Log-likelihood: {log_likelihood:.6f}, Loss: {loss:.6f}")
        
        if self.verbose:
            print(f"Binary Logistic Regression training completed:")
            print(f"  Number of features: {self.n_features}")
            print(f"  Final log-likelihood: {self.log_likelihood_history[-1]:.6f}")
            print(f"  Final loss: {self.loss_history[-1]:.6f}")
            print(f"  Total iterations: {len(self.loss_history)}")
            print(f"  Weights: {self.weights}")
            print(f"  Bias: {self.bias}")
    
    def predict_proba(self, X):
        """
        Predict class probabilities.
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, n_features)
            Input data
            
        Returns:
        --------
        probabilities : numpy array, shape (n_samples, 2)
            Class probabilities [P(class=0), P(class=1)]
        """
        z = X @ self.weights + self.bias
        prob_class_1 = self._sigmoid(z)
        prob_class_0 = 1 - prob_class_1
        
        return np.column_stack([prob_class_0, prob_class_1])
    
    def predict(self, X):
        """
        Predict class labels.
        
        Parameters:
        -----------
        X : numpy array, shape (n_samples, n_features)
            Input data
            
        Returns:
        --------
        predictions : numpy array, shape (n_samples,)
            Predicted class labels (original labels, not 0/1)
        """
        probabilities = self.predict_proba(X)
        # Predict class 1 if probability > 0.5
        predictions_binary = (probabilities[:, 1] > 0.5).astype(int)
        
        # Map back to original labels
        predictions = np.array([self.inverse_label_map[pred] for pred in predictions_binary])
        
        return predictions
    
    def save_model(self, filepath):
        """Save the fitted model to a file."""
        model_data = {
            'weights': self.weights,
            'bias': self.bias,
            'n_features': self.n_features,
            'label_map': self.label_map,
            'inverse_label_map': self.inverse_label_map,
            'loss_history': self.loss_history,
            'log_likelihood_history': self.log_likelihood_history
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load a fitted model from a file."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        self.weights = model_data['weights']
        self.bias = model_data['bias']
        self.n_features = model_data['n_features']
        self.label_map = model_data['label_map']
        self.inverse_label_map = model_data['inverse_label_map']
        self.loss_history = model_data.get('loss_history', [])
        self.log_likelihood_history = model_data.get('log_likelihood_history', [])
        print(f"Model loaded from {filepath}")

