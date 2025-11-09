"""
MNIST Data Loader
CSE 575 Statistical Machine Learning - Project 1
Author: Yuntao(Kevin) Tan
"""

import numpy as np
import struct
import os
from urllib.request import urlretrieve
import gzip


def download_mnist():
    """
    Download MNIST dataset if not already present.
    Downloads from reliable sources with fallback options.
    """
    # Try multiple sources
    base_urls = [
        'https://storage.googleapis.com/cvdf-datasets/mnist/',
        'http://yann.lecun.com/exdb/mnist/',
    ]
    
    files = {
        'train_images': 'train-images-idx3-ubyte.gz',
        'train_labels': 'train-labels-idx1-ubyte.gz',
        'test_images': 't10k-images-idx3-ubyte.gz',
        'test_labels': 't10k-labels-idx1-ubyte.gz'
    }
    
    data_dir = 'mnist_data'
    os.makedirs(data_dir, exist_ok=True)
    
    for key, filename in files.items():
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            downloaded = False
            for base_url in base_urls:
                try:
                    url = base_url + filename
                    print(f"Downloading {filename} from {base_url}...")
                    urlretrieve(url, filepath)
                    print(f"Downloaded {filename}")
                    downloaded = True
                    break
                except Exception as e:
                    print(f"Failed to download from {base_url}: {e}")
                    continue
            
            if not downloaded:
                raise RuntimeError(f"Failed to download {filename} from all sources")
        else:
            print(f"{filename} already exists")
    
    return data_dir


def read_idx_file(filepath):
    """
    Read IDX file format used by MNIST.
    
    Parameters:
    -----------
    filepath : str
        Path to the IDX file
        
    Returns:
    --------
    data : numpy array
        Data from the IDX file
    """
    with gzip.open(filepath, 'rb') as f:
        # Read magic number
        magic = struct.unpack('>I', f.read(4))[0]
        
        # Determine data type and dimensions
        if magic == 2051:  # Image file
            num_images = struct.unpack('>I', f.read(4))[0]
            rows = struct.unpack('>I', f.read(4))[0]
            cols = struct.unpack('>I', f.read(4))[0]
            
            # Read image data
            data = np.frombuffer(f.read(), dtype=np.uint8)
            data = data.reshape(num_images, rows, cols)
            
        elif magic == 2049:  # Label file
            num_labels = struct.unpack('>I', f.read(4))[0]
            
            # Read label data
            data = np.frombuffer(f.read(), dtype=np.uint8)
            
        else:
            raise ValueError(f"Unknown magic number: {magic}")
    
    return data


def load_mnist(data_dir=None, normalize=True, flatten=True):
    """
    Load MNIST dataset.
    
    Parameters:
    -----------
    data_dir : str, optional
        Directory containing MNIST files. If None, downloads them.
    normalize : bool
        Whether to normalize pixel values to [0, 1]
    flatten : bool
        Whether to flatten images to 1D vectors
        
    Returns:
    --------
    X_train : numpy array
        Training images
    y_train : numpy array
        Training labels
    X_test : numpy array
        Test images
    y_test : numpy array
        Test labels
    """
    # Download if needed
    if data_dir is None:
        data_dir = download_mnist()
    
    # Load training data
    train_images_path = os.path.join(data_dir, 'train-images-idx3-ubyte.gz')
    train_labels_path = os.path.join(data_dir, 'train-labels-idx1-ubyte.gz')
    
    X_train = read_idx_file(train_images_path)
    y_train = read_idx_file(train_labels_path)
    
    # Load test data
    test_images_path = os.path.join(data_dir, 't10k-images-idx3-ubyte.gz')
    test_labels_path = os.path.join(data_dir, 't10k-labels-idx1-ubyte.gz')
    
    X_test = read_idx_file(test_images_path)
    y_test = read_idx_file(test_labels_path)
    
    # Normalize pixel values
    if normalize:
        X_train = X_train.astype(np.float32) / 255.0
        X_test = X_test.astype(np.float32) / 255.0
    
    # Flatten images
    if flatten:
        X_train = X_train.reshape(X_train.shape[0], -1)
        X_test = X_test.reshape(X_test.shape[0], -1)
    
    print(f"MNIST dataset loaded:")
    print(f"  Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
    print(f"  Test set: {X_test.shape[0]} samples, {X_test.shape[1]} features")
    print(f"  Number of classes: {len(np.unique(y_train))}")
    
    return X_train, y_train, X_test, y_test


def get_subset(X, y, n_samples_per_class=None, classes=None):
    """
    Get a subset of the dataset.
    
    Parameters:
    -----------
    X : numpy array
        Input data
    y : numpy array
        Labels
    n_samples_per_class : int, optional
        Number of samples per class to include
    classes : array-like, optional
        Classes to include. If None, includes all classes.
        
    Returns:
    --------
    X_subset : numpy array
        Subset of input data
    y_subset : numpy array
        Subset of labels
    """
    if classes is None:
        classes = np.unique(y)
    
    indices = []
    for c in classes:
        class_indices = np.where(y == c)[0]
        if n_samples_per_class is not None:
            class_indices = class_indices[:n_samples_per_class]
        indices.extend(class_indices)
    
    indices = np.array(indices)
    np.random.shuffle(indices)
    
    return X[indices], y[indices]

