"""
Data utilities for PneumoniaMNIST medical imaging dataset.

This module provides comprehensive data loading, preprocessing, and exploration
utilities specifically designed for the PneumoniaMNIST binary classification task.
Handles clinical chest X-ray data with medical imaging best practices and
exploratory analysis tools for understanding dataset characteristics.

Key features:
    - Medical imaging data loading with clinical preprocessing
    - Balanced subset creation for rapid experimentation
    - Comprehensive dataset analysis and visualization
    - Clinical context integration for medical imaging applications
"""

import random
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from medmnist import PneumoniaMNIST


# Clinical class mapping for pneumonia detection
PNEUMONIA_CLASSES = {
    0: "Normal",
    1: "Pneumonia"
}


def load_pneumoniamnist(split: str = "train", download: bool = True, 
                          size: int = 28, batch_size: int = 32, 
                          as_rgb: bool = True, subset_size: Optional[int] = None) -> DataLoader:
    """
    Load PneumoniaMNIST dataset with clinical preprocessing for binary pneumonia detection.
    
    Creates standardized data loaders with medical imaging preprocessing optimized
    for transfer learning from ImageNet pretrained models. Includes balanced subset
    creation for rapid experimentation and development.
    
    Args:
        split: Dataset split to load ('train', 'val', or 'test')
        download: Whether to download the dataset if not locally available
        size: Target image resolution (28, 64, 128, or 224 pixels)
        batch_size: Batch size for training/inference optimization
        as_rgb: Convert grayscale medical images to RGB for pretrained model compatibility
        subset_size: Optional size limit for rapid experimentation. If provided,
                    creates a balanced subset maintaining class distribution.
        
    Returns:
        Configured DataLoader with medical imaging preprocessing and optimization
    
    Note:
        ImageNet normalization is applied for optimal transfer learning performance
        with pretrained models. RGB conversion ensures compatibility with standard
        computer vision architectures while preserving medical image information.
        
    Example:
        >>> # Load full training set
        >>> train_loader = load_pneumoniamnist('train', size=224, batch_size=16)
        >>> 
        >>> # Load balanced subset for rapid experimentation
        >>> dev_loader = load_pneumoniamnist('train', subset_size=1000, batch_size=32)
        >>> print(f"Development set: {len(dev_loader.dataset)} samples")
    """
    # Define medical imaging preprocessing pipeline
    transform = transforms.Compose([
        transforms.ToTensor(),
        # ImageNet normalization for optimal pretrained model performance
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load PneumoniaMNIST with clinical configuration
    dataset = PneumoniaMNIST(
        split=split,
        transform=transform,
        download=download,
        size=size,
        as_rgb=as_rgb  # RGB conversion for pretrained model compatibility
    )
    
    # Create balanced subset if requested for development
    if subset_size is not None:
        dataset = _create_subset(dataset, subset_size)
    
    # Configure DataLoader with medical imaging optimizations
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=(split == 'train'),  # Shuffle training data for generalization
        num_workers=2,               # Parallel data loading for performance
        pin_memory=True              # GPU memory optimization for CUDA
    )
    
    return dataloader


def _create_subset(dataset, subset_size: int) -> Subset:
    """
    Create a balanced subset maintaining clinical class distribution.
    
    Ensures representative sampling across normal and pneumonia cases for
    rapid development and experimentation while preserving the underlying
    class distribution critical for medical imaging validation.
    
    Args:
        dataset: Original PneumoniaMNIST dataset
        subset_size: Target number of samples for the subset
        
    Returns:
        Balanced Subset maintaining original class proportions
        
    Note:
        Maintains clinical class balance to ensure development results
        translate to full dataset performance. Critical for medical
        imaging where class imbalance affects diagnostic accuracy.
    """
    total_size = len(dataset)
    
    if subset_size >= total_size:
        warnings.warn(f"Requested subset size ({subset_size}) >= total size ({total_size}), using full dataset")
        return dataset
    
    # Separate indices by clinical class for balanced sampling
    indices = list(range(total_size))
    normal_indices: List[int] = []
    pneumonia_indices: List[int] = []
    
    # Classify samples by medical diagnosis
    for idx in indices:
        _, label = dataset[idx]
        if label.item() == 0:
            normal_indices.append(idx)
        else:
            pneumonia_indices.append(idx)
    
    # Calculate balanced subset composition preserving clinical distribution
    total_normal = len(normal_indices)
    total_pneumonia = len(pneumonia_indices)
    pneumonia_ratio = total_pneumonia / total_size
    
    # Maintain clinical class proportions in subset
    subset_pneumonia = min(int(subset_size * pneumonia_ratio), total_pneumonia)
    subset_normal = min(subset_size - subset_pneumonia, total_normal)
    
    # Random sampling within each clinical class
    random.shuffle(normal_indices)
    random.shuffle(pneumonia_indices)
    
    selected_indices = (pneumonia_indices[:subset_pneumonia] + 
                       normal_indices[:subset_normal])
    random.shuffle(selected_indices)  # Final randomization for training
    
    print(f"Created balanced clinical subset: {len(selected_indices)} samples "
          f"({subset_pneumonia} pneumonia, {subset_normal} normal)")
    
    return Subset(dataset, selected_indices)


def get_dataset_info(use_binary: bool = True) -> Dict[str, Any]:
    """
    Retrieve comprehensive PneumoniaMNIST dataset information and clinical context.
    
    Provides detailed metadata about the medical imaging dataset including
    clinical context, sample counts, and preprocessing specifications for
    research documentation and clinical validation planning.
    
    Args:
        use_binary: Whether to return binary classification information (deprecated parameter)
        
    Returns:
        Dictionary containing comprehensive dataset metadata:
            - Clinical context and medical significance
            - Sample counts and class distribution
            - Technical specifications and processing options
    
    Example:
        >>> info = get_dataset_info()
        >>> print(f"Dataset: {info['name']}")
        >>> print(f"Clinical task: {info['task']}")
        >>> print(f"Total samples: {info['total_samples']:,}")
    """
    return {
        "name": "PneumoniaMNIST",
        "task": "Binary classification (Normal vs Pneumonia)",
        "classes": ["Normal", "Pneumonia"],
        "num_classes": 2,
        "source": "Chest X-ray Images (Pneumonia) from Kaggle",
        "original_size": "Various sizes (medical imaging protocols vary)",
        "processed_sizes": [28, 64, 128, 224],  # Available preprocessing resolutions
        "medical_context": "Pneumonia detection in chest X-rays for clinical decision support",
        "samples": {
            "train": 4708, 
            "val": 524, 
            "test": 624
        },
        "total_samples": 5856,
        "clinical_significance": "Early pneumonia detection critical for patient outcomes",
        "preprocessing_note": "ImageNet normalization applied for transfer learning optimization"
    }


def get_sample_batch(dataloader: DataLoader) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extract a single batch for testing, profiling, and development purposes.
    
    Provides convenient access to representative data batch for model testing,
    performance profiling, and rapid development iteration.
    
    Args:
        dataloader: Configured DataLoader for batch extraction
        
    Returns:
        Tuple containing:
            - Input tensor batch with shape (batch_size, channels, height, width)
