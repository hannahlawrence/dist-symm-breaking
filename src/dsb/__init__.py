"""
dsb - Distributional Symmetry Breaking metrics for ML

A library for measuring and analyzing distributional symmetry breaking
in machine learning models.
"""

__version__ = "0.1.0"

# Core datasets
from .datasets import (
    BaseDataset,
    DATASET_REGISTRY,
    MetaAugmentedDataset,
    MetaDetectionDataset,
    MetaPairDetectionDataset,
    QM9Base,
    MNISTDataset,
    GaussianDataset,
    ToyCircleDataset,
    SwissRollDataset,
)

# Training utilities
from .train import train_model, evaluate_model

# Key model architectures
from .models import (
    TransformerModel,
    Graphormer3D,
    SimpleCNN,
    VisionTransformer,
    E3ConvNet,
)

# Utility functions
from .utils import (
    rotate_molecule,
    canonicalize_molecule,
    generate_random_quaternion,
    preprocess,
)

__all__ = [
    # Package info
    "__version__",
    # Datasets
    "BaseDataset",
    "DATASET_REGISTRY",
    "MetaAugmentedDataset",
    "MetaDetectionDataset",
    "MetaPairDetectionDataset",
    "QM9Base",
    "MNISTDataset",
    "GaussianDataset",
    "ToyCircleDataset",
    "SwissRollDataset",
    # Training
    "train_model",
    "evaluate_model",
    # Models
    "TransformerModel",
    "Graphormer3D",
    "SimpleCNN",
    "VisionTransformer",
    "E3ConvNet",
    # Utils
    "rotate_molecule",
    "canonicalize_molecule",
    "generate_random_quaternion",
    "preprocess",
]
