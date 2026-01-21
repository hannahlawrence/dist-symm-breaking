"""
dsb - Distributional Symmetry Breaking metrics for ML

A library for measuring and analyzing distributional symmetry breaking
in machine learning models.
"""

__version__ = "0.1.0"

from .datasets import (
    BaseDataset,
    DATASET_REGISTRY,
    MetaAugmentedDataset,
    MetaDetectionDataset,
    MetaPairDetectionDataset,
)
from .train import train_model, evaluate_model

__all__ = [
    "__version__",
    "BaseDataset",
    "DATASET_REGISTRY",
    "MetaAugmentedDataset",
    "MetaDetectionDataset",
    "MetaPairDetectionDataset",
    "train_model",
    "evaluate_model",
]
