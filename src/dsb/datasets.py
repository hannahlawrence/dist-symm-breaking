import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch_geometric.datasets import QM9, MD17, ModelNet
from atomic_datasets import QM9 as QM9Atomic
from torch_geometric.loader import DataLoader
from torch.utils.data import Dataset
from torch_geometric.nn import GCNConv, global_mean_pool, MessagePassing
from torch_geometric.utils import add_self_loops, degree
import numpy as np
from scipy.spatial.transform import Rotation as R
from sklearn.model_selection import train_test_split
import time
from . import utils
from . import models
from .utils import rotate_molecule, generate_random_quaternion, canonicalize_molecule, generate_many_random_quaternions#, normalize_outputs, unnormalize_outputs
import copy
import random
import os
import torch_geometric
import e3tools
import matplotlib.pyplot as plt
from torch_geometric.transforms import SamplePoints
from torch_geometric.nn import knn_graph
from abc import ABC, abstractmethod
import pickle

from typing import Optional, Callable, Any, Tuple, Dict
from glob import glob
from tqdm import tqdm

# UNUSED CLASS - Commented out as it's never used in main.py
# class RotatedQM9Dataset(QM9):
#     def __init__(self, root, quaternions, split="train", apply_random_rot_frac=False, quat_ids=None):
#         super().__init__(root)
#         self.split = split

#         #self.data, self.slices = self.processed_paths()
#         self.apply_random_rot_frac = apply_random_rot_frac
#         print('RANDOM ROT: ', self.apply_random_rot_frac)

#         # generate random quaternions up here
#         ds_len = super().__len__
#         self.quaternions = quaternions 
#         self.quat_ids = quat_ids


#     def __getitem__(self, idx):
#         data = super().__getitem__(idx)

#         if self.apply_random_rot_frac > 0:
#           if torch.rand(1)[0] < self.apply_random_rot_frac:
#             data = rotate_molecule(data, generate_random_quaternion())

#         quaternion = self.quaternions[idx] #generate_random_quaternion()
#         rotated_data = rotate_molecule(data, quaternion)
#         #print('quaternion shape at generation', quaternion.shape)
#         rotated_data.quaternion = torch.tensor(quaternion, dtype=torch.float32).reshape(1,4)
#         if self.quat_ids is not None:
#           rotated_data.quat_id = self.quat_ids[idx]
#           label = rotated_data.quat_id
#         else:
#           label = rotated_data.quaternion

#         return rotated_data
    
# UNUSED CLASS - Commented out as it's never used in main.py
# class RotatedModelNetDataset(ModelNet):
#     def __init__(self, root, quaternions, split="train", apply_random_rot_frac=False, quat_ids=None):
#         super().__init__(root)
#         self.split = split

#         #self.data, self.slices = self.processed_paths()
#         self.apply_random_rot_frac = apply_random_rot_frac
#         print('RANDOM ROT: ', self.apply_random_rot_frac)

#         # generate random quaternions up here
#         ds_len = super().__len__
#         self.quaternions = quaternions 
#         self.quat_ids = quat_ids


#     def __getitem__(self, idx):
#         data = super().__getitem__(idx)

#         if self.apply_random_rot_frac > 0:
#           if torch.rand(1)[0] < self.apply_random_rot_frac:
#             data = rotate_molecule(data, generate_random_quaternion())

#         quaternion = self.quaternions[idx] #generate_random_quaternion()
#         rotated_data = rotate_molecule(data, quaternion)
#         #print('quaternion shape at generation', quaternion.shape)
#         rotated_data.quaternion = torch.tensor(quaternion, dtype=torch.float32).reshape(1,4)
#         if self.quat_ids is not None:
#           rotated_data.quat_id = self.quat_ids[idx]
#           label = rotated_data.quat_id
#         else:
#           label = rotated_data.quaternion

#         return rotated_data
    



# BaseDataset interface to host optional static operator hooks.
# Datasets can implement these static methods to provide
# canonicalize, label, and transform operators without changing
# their existing __len__/__getitem__ behaviors.
# 
# Note: Inherits from Dataset (not just ABC) to ensure proper PyTorch DataLoader
# collation behavior, especially for scalar labels. The ABC abstract methods
# still enforce the interface contract.
class BaseDataset(torch.utils.data.Dataset): #, ABC):
    """
    Base dataset class that defines the interface for all datasets.
    
    Each dataset should implement the required methods and can optionally
    override the static operator methods for dataset-specific behavior.
    
    CRITICAL: Order of Operations in MetaAugmentedDataset
    ====================================================
    When datasets are wrapped by MetaAugmentedDataset, the operators are called
    in a specific order that is FUNDAMENTAL to the system's design:
    
    1. transform_operator() - Applied FIRST (canonicalization, rotation, etc.)
    2. label_operator()    - Applied LAST (extract labels from transformed data)
    
    This order ensures:
    - Labels are invariant to transformations (rotation shouldn't change energy labels)
    - Consistent data processing pipeline across all datasets
    - Predictable behavior for augmentation and canonicalization
    
    Also, note that for the use case of randomly augmenting some of the dataset before running a non-detection task, the transform_operator needs to work both before and after the label_operator has been applied. (for the detection task, the label_operator is set to None)

    The order is: Raw Data → Transforms → Label Extraction → (data, label)
    """
    
    def __init__(self, dataset_cfg=None, **kwargs):
        """
        Initialize the dataset with configuration.
        
        Args:
            dataset_cfg: Configuration object containing dataset-specific parameters (optional)
            **kwargs: Additional dataset-specific arguments
        """
        self.dataset_cfg = dataset_cfg
        if dataset_cfg is not None:
            self.name = dataset_cfg.name
        else:
            self.name = None
        
    #@abstractmethod
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        pass
    
    #@abstractmethod
    def __getitem__(self, idx: int) -> Any:
        """Return a sample from the dataset."""
        pass
    
    def canonicalize_operator(self, data: Any, idx: int) -> Any:
        """
        Canonicalization operator - applied FIRST in the processing pipeline.
        
        This operator standardizes the orientation/position of data samples
        (e.g., canonicalizing molecule orientations, point cloud alignments).
        Applied before any other transforms to ensure consistent data representation.
        
        Args:
            data: Input data sample
            idx: Sample index
            
        Returns:
            Canonicalized data sample
        """
        pass
        #return data
    
    def label_operator(self, data: Any) -> Tuple[Any, Any]:
        """
        Label operator - applied LAST in the processing pipeline.
        
        This operator extracts labels from the FINAL transformed data.
        Applied after all transforms (canonicalization, rotation, etc.) to ensure
        labels are computed from the processed data, not the original raw data.
        
        Args:
            data: Input data sample (already transformed by canonicalize/transform operators)
            
        Returns:
            Tuple of (data, label) where data is the final transformed sample
        """
        pass
        # if isinstance(data, tuple) and len(data) == 2:
        #     return data  # Already has (data, label) format
        # else:
        #     # Assume data is the label itself for simple cases
        #     return data, data
    
    def transform_operator(self, data: Any, idx: int) -> Any:
        """
        Transform operator - applied AFTER canonicalization but BEFORE label extraction.
        
        This operator applies data augmentation transforms (e.g., rotation, scaling)
        to the canonicalized data. Applied after canonicalization to ensure
        consistent augmentation from a standardized starting point.
        
        Args:
            data: Input data sample (already canonicalized)
            idx: Sample index
            
        Returns:
            Transformed data sample (ready for label extraction)
        """
        pass
    #return data


# UNUSED CLASS - Commented out as it's never used in main.py (replaced by EfficientLocalQM9)
# class LocalQM9Dataset(QM9, BaseDataset):
#     # try 1 at local dataset - too slow?
#     def __init__(self, root):
#         super().__init__(root)

#     def __getitem__(self, idx):
#         data = super().__getitem__(idx) 
#         num_nodes = data.x.shape[0]
#         node_idx = int(torch.randint(num_nodes, (1,)))
#         sub_data = utils.get_neighborhood_data(data, node_idx)
#         return sub_data

#     @staticmethod
#     def canonicalize_operator(data, idx, dataset_cfg):
#         return data

#     @staticmethod
#     def label_operator(data, dataset_cfg, base_dataset=None, transform_operator=None):
#         if isinstance(data, (list, tuple)) and len(data) == 2:
#             return data
#         return data, None

#     @staticmethod
#     def transform_operator(data, idx, dataset_cfg):
#         return data
    
# TODO:
# class LocalModelNetDataset(ModelNet):
#     # try 1 at local dataset - too slow?
#     def __init__(self, root):
#         super().__init__(root)    


# try 2 at local
# from torch_geometric.data import Data, Dataset
#from torch_geometric.utils import subgraph
# this is the one that's used
class EfficientLocalQM9(torch_geometric.data.Dataset, BaseDataset):
    def __init__(self, root, transform=None, pre_transform=None, specific_file='small2_processed_qm9.pt'):
        super().__init__(root, transform, pre_transform)
        print(f'loading from {specific_file}')
        self.root = root
        self.specific_file = specific_file
        self.full_file_path = os.path.join(root, specific_file)
        
        if not os.path.exists(self.full_file_path):
            self.generate_data()

        self.data_list = torch.load(self.full_file_path, weights_only=False)

    def generate_data(self):
        print('Should not be generating data! Your file was not found.')
        dataset = QM9(root=os.path.join(os.path.dirname(self.root), 'qm9'))
        dataset_len = len(dataset)
        some_graphs = []
        num_nodes_per_graph = 3
        start = time.time()
        counter = 0
        for i, mol in enumerate(dataset):
            if counter > 500000:
                break
            if i % 1000 == 0 and i>0:
                elapsed = (time.time() - start) / 60.0
                estimated_remaining = (elapsed / i) * (dataset_len - i)
                print(f'{i} {elapsed} min cumulative.    estimated remaining {estimated_remaining} min, or {estimated_remaining/60.0} hours')
            num_nodes = mol.pos.size(0)
            for ig in range(num_nodes_per_graph):
                node_idx = torch.randint(low=0, high=num_nodes, size=(1,))
                sub_data = utils.get_neighborhood_data(mol, node_idx, idx_to_use=counter)
                counter += 1
                some_graphs.append(sub_data)

        # Save the list of processed graphs
        torch.save(some_graphs, self.full_file_path)

    def len(self):
        return len(self.data_list)

    def get(self, idx):
        return self.data_list[idx]

    @staticmethod
    def canonicalize_operator(data, idx, dataset_cfg):
        method = getattr(dataset_cfg.augment_args, 'canonicalize_method', 'PCA')
        return utils.canonicalize_molecule(data, method=method)

    @staticmethod
    def label_operator(data, dataset_cfg, base_dataset=None, transform_operator=None):
        if isinstance(data, (list, tuple)) and len(data) == 2:
            return data
        return data, None

    @staticmethod
    def transform_operator(data, idx, dataset_cfg):
        fixed_quats = utils.get_fixed_quaternions()
        if getattr(dataset_cfg, 'randomized_transform', False):
            return utils.randomized_rotation(data, idx, fixed_quats)
        return utils.memoized_rotation(data, idx, fixed_quats)
    
class QM7TensorDataset(torch_geometric.data.Dataset, BaseDataset):
    """
    Data from QM7b https://www.nature.com/articles/s41597-019-0157-8/tables/2 CCSD level.
    Loads data directly from .xyz files into list.  
    
    """
    def __init__(self, file_dir, pattern = "molecule*.xyz", transform=None, pre_transform=None, filter_polar = False,filter_low_symm = False):
        super().__init__()
        self.file_dir = file_dir
        self.files = sorted(glob(os.path.join(self.file_dir,pattern)))
        # maybe shouldn't load into memory here but the dataset isn't that big atm
        # shouldn't canonicalize here bc then the entire dataset will automatically be canonicalized
        # if filter_polar, filter for nonzero dipoles
        if filter_polar:
            self.files = [f for f in self.files if np.linalg.norm(utils.parse_qm7_xyz_to_data(f)['dipole']) > 0.1]
            print(f'Filtered {len(self.files)} files with nonzero dipoles from {len(glob(os.path.join(self.file_dir,pattern)))} total files.') 
        ### TODO implement this tomorrow
        if filter_low_symm:
            pass
        self.data_list = [utils.parse_qm7_xyz_to_data(f) for f in self.files]
        self.transform = transform
        
        # Compute fixed quaternions once
        self.fixed_quats = utils.get_fixed_quaternions()

    def __len__(self):
        return len(self.data_list)
    
    ### add edge index here 
    def add_edge_index(self, data):
        import e3tools
        # batch should be None for individual graphs (it's set by DataLoader during batching)
        batch = getattr(data, 'batch', None)
        data.edge_index = e3tools.radius_graph(data.pos, 5.0, batch)
    
    def __getitem__(self, idx):
        """
        Args:
            idx (int): Index of the data sample.
        
        Returns:
            sample (Data): The data sample at the given index.
        """
        sample = self.data_list[idx]

        self.add_edge_index(sample)
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample

    def canonicalize_operator(self, data, idx):
        method = getattr(self.dataset_cfg.augment_args, 'canonicalize_method', 'closest')
        return utils.canonicalize_qm7(data, method=method)

    def label_operator(self, data):
        if isinstance(data, (list, tuple)) and len(data) == 2:
            return data
        return data, None

    def transform_operator(self, data, idx):
        if getattr(self.dataset_cfg, 'randomized_transform', False):
            return utils.randomized_rotation_qm7(data, idx, self.fixed_quats)
        return utils.memoized_rotation_qm7(data, idx, self.fixed_quats)

class QM9Base(BaseDataset):
    """
    Base class providing shared operator methods for QM9 dataset variants.
    Contains canonicalize_operator, transform_operator, and label_operator
    that are common to all QM9 dataset implementations.
    """
    
    def initialize_qm9_operators(self, base_dataset_for_stats=None, target='All'):
        """
        Initialize expensive operations once for QM9 datasets.
        This should be called after dataset_cfg is set.
        
        Args:
            base_dataset_for_stats: Dataset instance to compute statistics from
            target: Target property name
        """
        if base_dataset_for_stats is None:
            base_dataset_for_stats = self
        
        # Determine if this is an atomic dataset
        is_atomic = self.dataset_cfg is not None and 'atomic' in self.dataset_cfg.name
        
        # Compute means/stds once
        if is_atomic:
            self.means, self.stds = utils.get_qm9_atomic_means_stds(base_dataset_for_stats, target)
        else:
            self.means, self.stds = utils.get_qm9_means_stds(base_dataset_for_stats, target)
        
        # Compute fixed quaternions once
        self.fixed_quats = utils.get_fixed_quaternions()
    
    def canonicalize_operator(self, data, idx):
        """Canonicalize QM9 molecule using PCA method."""
        method = getattr(self.dataset_cfg.augment_args, 'canonicalize_method', 'PCA')
        return utils.canonicalize_molecule(data, method=method)
    
    def transform_operator(self, data, idx):
        """Apply rotation transform to QM9 molecule using fixed quaternions."""
        if getattr(self.dataset_cfg, 'randomized_transform', False):
            return utils.randomized_rotation(data, idx, self.fixed_quats)
        return utils.memoized_rotation(data, idx, self.fixed_quats)
    
    def label_operator(self, data):
        """
        Label operator for QM9 datasets.
        Automatically determines whether to use atomic or standard QM9 functions
        based on the dataset name in dataset_cfg.
        """
        if isinstance(data, (list, tuple)) and len(data) == 2:
            return data
        
        # Determine if this is an atomic dataset
        dset_name = self.dataset_cfg.name
        is_atomic = 'atomic' in dset_name
        
        # Extract/normalize label using cached means/stds
        if is_atomic:
            return utils.get_label_from_qm9_element_atomic(data, self.means, self.stds, target=self.dataset_cfg.target)
        else:
            return utils.get_label_from_qm9_element(data, self.means, self.stds, target=self.dataset_cfg.target)

class ModelNetDataset(BaseDataset):
    def __init__(self, root, name='40', transform=None, classes=-1):
        super().__init__()
        self.root = root
        self.name = name
        self.transform = transform
        self.classes = classes
        self.base_dataset = ModelNet(root=root, name=name, transform=transform)
        
        if classes != -1:
            if isinstance(classes, (int, np.integer)):
                classes = [classes]
            indices = torch.where(torch.tensor([label in classes for label in self.base_dataset.data.y]))[0]
            self.data = self.base_dataset[indices]
        else:
            self.data = self.base_dataset
        
        # Compute fixed quaternions once
        self.fixed_quats = utils.get_fixed_quaternions()
     
    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        data = self.data[idx]
        return data

    def canonicalize_operator(self, data, idx):
        method = getattr(self.dataset_cfg.augment_args, 'canonicalize_method', 'PCA')
        return canonicalize_molecule(data, method=method)

    def label_operator(self, data):
        if isinstance(data, (list, tuple)) and len(data) == 2:
            return data
        return data, None

    def transform_operator(self, data, idx):
        if getattr(self.dataset_cfg, 'randomized_transform', False):
            return utils.randomized_rotation(data, idx, self.fixed_quats)
        return utils.memoized_rotation(data, idx, self.fixed_quats)
    
class QM9AtomicPyG(QM9Base):
    """QM9 dataset in PyTorch Geometric format - with MRO inheritance."""

    def __init__(self, root_dir, dataset_cfg, target, start_index=None, end_index=None, transform: Optional[Callable] = None):
        super(QM9AtomicPyG, self).__init__(dataset_cfg=dataset_cfg)
        self.dataset = QM9Atomic(root_dir, start_index, end_index, check_with_rdkit=False)
        self.transform = transform
        self.root_dir = root_dir
        self.included_idxs, self.excluded_idxs = self.remove_uncharacterized()
        
        # Initialize operators with cached expensive computations
        self.initialize_qm9_operators(base_dataset_for_stats=self, target=target)
    
    def __len__(self):
        return len(self.dataset)
    
    @staticmethod
    def reorder_properties(prop_dict):
        target_names = [
            "mu", "alpha", "homo", "lumo", "gap", "r2", "zpve",
            "U0", "U", "H", "G", "Cv",
            "U0_atom", "U_atom", "H_atom", "G_atom", "A", "B", "C",
        ]

        name_to_key = {
            "U0": "u0", "U": "u298", "H": "h298", "G": "g298", "Cv": "cv",
            "U0_atom": "u0_atom", "U_atom": "u298_atom", "H_atom": "h298_atom", "G_atom": "g298_atom",
            "A": "A", "B": "B", "C": "C",
            "mu": "mu", "alpha": "alpha", "homo": "homo", "lumo": "lumo",
            "gap": "gap", "r2": "r2", "zpve": "zpve"
        }

        values = []
        for name in target_names:
            key = name_to_key[name]
            if key not in prop_dict:
                raise KeyError(f"Missing key '{key}' for target '{name}' in property dictionary.")
            values.append(prop_dict[key])

        return torch.as_tensor(values, dtype=torch.float32)
    
    def remove_uncharacterized(self):
        included_idxs, excluded_idxs = utils.remove_uncharacterized_molecules(self.root_dir)
        return included_idxs, excluded_idxs

    def add_edge_index(self, data):
        import e3tools
        # batch should be None for individual graphs (it's set by DataLoader during batching)
        batch = getattr(data, 'batch', None)
        data.edge_index = e3tools.radius_graph(data.pos, 5.0, batch)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        sample = torch_geometric.data.Data(
            pos=torch.as_tensor(sample["nodes"]["positions"], dtype=torch.float32),
            z=torch.as_tensor(sample["nodes"]["species"], dtype=torch.long),
            y=self.reorder_properties(sample['properties']).unsqueeze(0)
        )
        
        self.add_edge_index(sample) 
        if self.transform:
            sample = self.transform(sample)
        return sample

class QM9AtomicPyG_allinone(torch.utils.data.Dataset):
    """
    QM9 dataset in PyTorch Geometric format - FLAT VERSION with no inheritance chain.
    This version has everything inline to test MRO overhead hypothesis.
    """

    def __init__(self, root_dir, start_index = None, end_index = None,transform: Optional[Callable] = None, dataset_cfg: Optional = None):
        super(QM9AtomicPyG, self).__init__()
        self.dataset = QM9Atomic(root_dir, start_index, end_index, check_with_rdkit=False)
        self.transform = transform
        self.root_dir = root_dir
        self.included_idxs, self.excluded_idxs = self.remove_uncharacterized()
        # No BaseDataset init, no dataset_cfg, no name

        # does this still work???
        # FIX THIS!!
        means, stds = utils.get_qm9_atomic_means_stds(self.dataset, 'All')
        self.means, self.stds = means, stds

    def __len__(self):
        return len(self.dataset)

    @staticmethod
    def reorder_properties(prop_dict):
        target_names = [
            "mu", "alpha", "homo", "lumo", "gap", "r2", "zpve",
            "U0", "U", "H", "G", "Cv",
            "U0_atom", "U_atom", "H_atom", "G_atom", "A", "B", "C",
        ]

        name_to_key = {
            "U0": "u0", "U": "u298", "H": "h298", "G": "g298", "Cv": "cv",
            "U0_atom": "u0_atom", "U_atom": "u298_atom", "H_atom": "h298_atom", "G_atom": "g298_atom",
            "A": "A", "B": "B", "C": "C",
            "mu": "mu", "alpha": "alpha", "homo": "homo", "lumo": "lumo",
            "gap": "gap", "r2": "r2", "zpve": "zpve"
        }

        values = []
        for name in target_names:
            key = name_to_key[name]
            if key not in prop_dict:
                raise KeyError(f"Missing key '{key}' for target '{name}' in property dictionary.")
            values.append(prop_dict[key])

        return torch.as_tensor(values,dtype=torch.float32)
    
    #### todo add removing uncharacterized molecules to the class!!!
    def remove_uncharacterized(self):
        included_idxs, excluded_idxs = utils.remove_uncharacterized_molecules(self.root_dir)
        return included_idxs, excluded_idxs

    ### add edge index here 
    def add_edge_index(self, data):
        import e3tools
        # batch should be None for individual graphs (it's set by DataLoader during batching)
        batch = getattr(data, 'batch', None)
        data.edge_index = e3tools.radius_graph(data.pos, 5.0, batch)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        sample = torch_geometric.data.Data(
            pos=torch.as_tensor(sample["nodes"]["positions"],dtype=torch.float32),
            z=torch.as_tensor(sample["nodes"]["species"],dtype=torch.long),
            y=self.reorder_properties(sample['properties']).unsqueeze(0)
        )
        
        self.add_edge_index(sample) 
        if self.transform:
            sample = self.transform(sample)
        return sample
    
    # Inline static operator methods to avoid MRO lookups
    @staticmethod
    def canonicalize_operator(data, idx, dataset_cfg):
        """Canonicalize QM9 molecule using PCA method."""
        method = getattr(dataset_cfg.augment_args, 'canonicalize_method', 'PCA')
        return utils.canonicalize_molecule(data, method=method)
    
    @staticmethod
    def transform_operator(data, idx, dataset_cfg):
        """Apply rotation transform to QM9 molecule using fixed quaternions."""
        fixed_quats = utils.get_fixed_quaternions()
        if getattr(dataset_cfg, 'randomized_transform', False):
            return utils.randomized_rotation(data, idx, fixed_quats)
        return utils.memoized_rotation(data, idx, fixed_quats)
    
    @staticmethod
    def label_operator(data, dataset_cfg, base_dataset=None, transform_operator=None):
        """Label operator for QM9 atomic datasets."""
        if isinstance(data, (list, tuple)) and len(data) == 2:
            return data
        
        # For atomic datasets - compute means/stds each time (no caching in flat version)
        means, stds = utils.get_qm9_atomic_means_stds(base_dataset, dataset_cfg.target)
        return utils.get_label_from_qm9_element_atomic(data, means, stds, target=dataset_cfg.target)

class QM9Wrapper(torch_geometric.datasets.QM9, QM9Base):
    """
    Wrapper class for torch_geometric.datasets.QM9 that adds operator methods.
    Inherits shared operators from QM9Base and implements QM9-specific label_operator.
    """
    
    def __init__(self, root, dataset_cfg, target, transform=None, pre_transform=None, pre_filter=None):
        torch_geometric.datasets.QM9.__init__(self, root, transform, pre_transform, pre_filter)
        BaseDataset.__init__(self, dataset_cfg=dataset_cfg)
        
        # Initialize operators with cached expensive computations
        self.initialize_qm9_operators(base_dataset_for_stats=self, target=target)

    def __getitem__(self, idx: int) -> Any:
        try:
            return super().__getitem__(idx)
        except Exception as e:
            print(f"exception {e} at index {idx} with length {self.__len__}")
    
    # No need to override __getitem__ - QM9's implementation works correctly with Subset
    # The MRO will correctly resolve to QM9.__getitem__ which handles indices properly

class MetaDetectionDataset(torch.utils.data.Dataset):
    """
    Data class for the binary classification problem of distinguishing between transformed and untransformed datapoints

    Parameters:
        base_dataset (torch.utils.data.Dataset): the base dataset to be transformed

        transform_operator (function): operator that applies the transform to an element of base_dataset (NOW INCLUDING the label). 
            one may or may not want this operator to be deterministic; for example, a new rotation may or may not be randomly drawn every time the transform_operator is called. for this reason, transform_operator  also accepts idx (the index in the dataset) as input

        transformed_class_balance (float): number between 0.0 and 1.0, indicating what fraction of the original dataset to transform

    """
    # transform_operator can do the precomputed rotation stuff
    def __init__(self, base_dataset, transform_operator, transformed_class_balance=0.5, rotate_everything=False, ignore_label=True):
        super().__init__()

        self.base_dataset = base_dataset
        self.transform_operator = transform_operator
        self.transformed_class_balance = transformed_class_balance

        dataset_size = len(self.base_dataset)

        # pick out which indices will be transformed
        transformed_inds = random.sample(range(dataset_size), int(transformed_class_balance*dataset_size))
        
        transformed_mask = torch.zeros(dataset_size).bool()
        transformed_mask[transformed_inds] = True

        self.transformed_inds = transformed_inds
        self.untransformed_inds = torch.where(torch.logical_not(transformed_mask))[0]
        self.transformed_mask = transformed_mask

        self.rotate_everything = rotate_everything
        self.ignore_label = ignore_label

    def __len__(self):
        return len(self.base_dataset)

    def set_rotate_everything(self, value):
        self.rotate_everything = value

    def __getitem__(self, idx):
        data = self.base_dataset[idx]

        if self.transformed_mask[idx]:
            data = self.transform_operator(data, idx)
            label = 1
        else:
            if self.rotate_everything:
                data = self.transform_operator(data, idx)
            label = 0

        if self.ignore_label:
            try:
                if isinstance(data, (list, tuple)) and len(data) > 1:
                    data = data[0]
            except TypeError:
                pass

        return data, label

# UNUSED CLASS - Commented out as it's never used in main.py
# this should probably be incorporated into the MetaDetectionDataset class
# but for now, it's separate
# class CanonicalizationMetaDetectionDataset(Dataset):
#     """
#     Binary classification dataset to detect whether (c(x), y) is a valid pair.

#     For each sample, we either:
#     - Return a matching pair (c(x), y(x)) with label 0.
#     - Return a mismatched pair (c(x), y(x')) with label 1.

#     Args:
#         base_dataset (Dataset): Dataset returning (x, y) pairs.
#         equivariant_model (nn.Module): Model to compute canonicalized representation c(x).
#         mismatch_fraction (float): Fraction of samples that should be mismatched (label=1).
#     """
#     def __init__(self, base_dataset, equivariant_model, mismatch_fraction=0.5):
#         super().__init__()
#         self.base_dataset = base_dataset
#         self.equivariant_model = equivariant_model
#         self.mismatch_fraction = mismatch_fraction

#         dataset_size = len(self.base_dataset)
#         num_mismatched = int(dataset_size * mismatch_fraction)

#         # Precompute mismatched indices
#         mismatched_inds = random.sample(range(dataset_size), num_mismatched)
#         self.mismatched_mask = torch.zeros(dataset_size, dtype=torch.bool)
#         self.mismatched_mask[mismatched_inds] = True

#     def __len__(self):
#         return len(self.base_dataset)

#     def __getitem__(self, idx):
#         x, y = self.base_dataset[idx]
#         c_x = self.equivariant_model(x)

#         if self.mismatched_mask[idx]:
#             # Pick a random different index for mismatched label
#             alt_idx = random.choice([i for i in range(len(self.base_dataset)) if i != idx])
#             _, y_alt = self.base_dataset[alt_idx]
#             y = y_alt
#             label = 1
#         else:
#             label = 0

#         # Concatenate c(x) and y for the classifier input
#         if isinstance(y, torch.Tensor):
#             pair = torch.cat([c_x, y], dim=-1)
#         else:
#             # Assume y is scalar or numpy; convert to tensor first
#             y_tensor = torch.tensor(y, dtype=c_x.dtype, device=c_x.device).unsqueeze(0)
#             pair = torch.cat([c_x, y_tensor], dim=-1)

#         return pair, label

    
class MetaPairDetectionDataset(torch.utils.data.Dataset):
    """
    Data class for the binary classification problem of distinguishing between transformed and untransformed datapoints

    Parameters:
        base_dataset (torch.utils.data.Dataset): the base dataset to be transformed. already includes the labels!

        mismatched_pair_balance (float): number between 0.0 and 1.0, indicating what fraction of the original dataset to transform. defaults to 0.5

    """
    # transform_operator can do the precomputed rotation stuff
    def __init__(self, base_dataset, mismatched_pair_balance=0.5):
        super().__init__()

        self.base_dataset = base_dataset
        self.mismatched_pair_balance = mismatched_pair_balance

        dataset_size = len(self.base_dataset)

        # pick out which indices will be transformed
        mismatched_inds = random.sample(range(dataset_size), int(mismatched_pair_balance*dataset_size))
        
        mismatch_mask = torch.zeros(dataset_size).bool()
        mismatch_mask[mismatched_inds] = True

        self.mismatched_inds = mismatched_inds
        self.matched_inds = torch.where(torch.logical_not(mismatch_mask))[0]
        self.mismatch_mask = mismatch_mask

        self.permutation_of_inds = np.random.permutation(dataset_size)

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        data = self.base_dataset[idx] 
        x, y = data

        if self.mismatch_mask[idx]:
            # 1: compute permutation
            label_ind = self.permutation_of_inds[idx]
            y = self.base_dataset[label_ind][1]
            label = 1
        else:
            # just get label, and return (data, label), class [0 or 1]
            label = 0

        return (x, y), label


class MetaAugmentedDataset(torch.utils.data.Dataset):
    """
    Data class for adjusting the distributions on orbits of an underlying base dataset.

    Parameters:
        base_dataset (torch.utils.data.Dataset): the base dataset to be transformed

        transform_list (list): a list of tuples (transform_operator, transformed_class_balance) that will be applied in order. transform_operator depends on the datapoint and idx and should be deterministic (otherwise, it can be applied in the dataloader like a usual train-time augmentation). transformed_class_balance is between 0.0 and 1.0 and describes the fraction of the dataset that this transform will apply to. **the transforms will be applied in the order that they are listed** 

            for example, transform_list might look like: [(apply_canonicalization_function, 1.0), (apply_rotation_function, 0.5)]
            after both are applied, the dataset is then half canonicalized, half randomly rotated. **we are assuming that the label is invariant to this transform! the code may need to be updated for equivariant tasks*

        label_operator (function): a function that returns the label for a given datapoint. in a simple (x,y) dataset, this might just take as input (x,y) and return y. for qm9, this is more complicated: extract y, and standardize the values. if None, no labels are made!

    """
    def __init__(self, base_dataset, transform_list, label_operator=None):
        super().__init__()

        self.base_dataset = base_dataset
        self.transform_list = transform_list
        self.transformed_inds = []
        self.untransformed_inds = []
        self.transformed_masks = []

        dataset_size = len(self.base_dataset)
        for _, transformed_class_balance in transform_list:

            # pick out which indices will be transformed
            transformed_inds = random.sample(range(dataset_size), int(transformed_class_balance*dataset_size))
            self.transformed_inds.append(transformed_inds)

            transformed_mask = torch.zeros(dataset_size).bool()
            transformed_mask[transformed_inds] = True
            self.transformed_masks.append(transformed_mask)

            untransformed_inds = torch.where(torch.logical_not(transformed_mask))[0]
            self.untransformed_inds.append(untransformed_inds)

        self.label_operator = label_operator

    def turn_off_transforms(self, indices, exclude_indices=None):
        """
        Turn off transforms for the given data indices.
        
        Args:
            indices: indices to turn off transforms for
            exclude_indices: list of transform indices to *exclude* (i.e., keep on)
        """
        exclude_indices = set(exclude_indices or [])
        for i, tm in enumerate(self.transformed_masks):
            if i not in exclude_indices:
                tm[indices] = False
                self.transformed_masks[i] = tm

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        data = self.base_dataset[idx]

        # print('here in __getitem__ from MetaAugmentedDataset')
        # print('    in MetaAugmentedDataset, data is of type: ', type(data), data)

        # changed order so that label_operator is last!
        for i, (transform_operator, _) in enumerate(self.transform_list):
            if self.transformed_masks[i][idx]:
                data = transform_operator(data, idx)
        
        # print('    AFTER TRANSFORM_OPERATOR in MetaAugmentedDataset, data is of type: ', type(data), data)

        # print(' in MetaAugmentedDataset, label_operator is of type: ', type(self.label_operator), self.label_operator)

        if self.label_operator is not None:
            data, label = self.label_operator(data)
            return data, label
        else:
            # Return (data, None) instead of just data to maintain consistent tuple format
            # This ensures torch_geometric.loader.DataLoader returns [DataBatch, None] not just DataBatch
            return data #, None


# UNUSED CLASS - Commented out as it's never used in main.py
# class DetectRotatedQM9Dataset(QM9):
#     def __init__(self, root, split="train", transformed_class_balance=0.5, apply_random_rot_frac=0, canonicalize=False, trivial_test=False, fixed_transform=True, fixed_rotation=True, fixed_quaternions=None): #, quat_ids=None):
        
#         # fixed_transform: fix which datapoints are from "transformed" dataset and which stay original
#         # fixed_rotation: whenever a rotation happens, is it going to be the same rotation always for that datapoint, or drawn independently at each query time?

#         super().__init__(root)
#         self.split = split

#         self.apply_random_rot_frac = apply_random_rot_frac
#         print('RANDOM ROT: ', self.apply_random_rot_frac)

#         self.transformed_class_balance = transformed_class_balance

#         # generate random quaternions up here
#         ds_len = super().__len__

#         num_elts = ds_len()

#         if fixed_transform:
#             do_rotation = torch.rand(num_elts) < apply_random_rot_frac
#             self.do_rotation = do_rotation
#             transformed_mask = torch.rand(num_elts) < transformed_class_balance
#             self.transformed_mask = transformed_mask
#         else:
#             self.transformed_mask = None
#             self.do_rotation = None 
#         if fixed_rotation and fixed_quaternions is None:
#           fixed_quaternions = generate_many_random_quaternions(num_elts)

#         self.fixed_quaternions = fixed_quaternions
#         self.fixed_transform = fixed_transform 
#         self.fixed_rotation = fixed_rotation 

#         self.canonicalize = canonicalize # before doing anything, canonicalize the data

#         self.trivial_test = trivial_test


#     def __getitem__(self, idx, verbose=False):
#         data = super().__getitem__(idx)

#         if self.canonicalize:
#             data = canonicalize_molecule(data)

#         if self.fixed_transform:
#             in_transformed_set = self.transformed_mask[idx]
#             do_rotation = self.do_rotation[idx]
#         else:
#             in_transformed_set = (torch.rand(1) < self.transformed_class_balance)
#             do_rotation = (torch.rand(1)) < self.apply_random_rot_frac

#         if in_transformed_set:
#             if do_rotation:
#                 if self.fixed_rotation:
#                     rot_to_apply = self.fixed_quaternions[idx]
#                 else:
#                     rot_to_apply = generate_random_quaternion()
#                 new_data = rotate_molecule(data, rot_to_apply)
#                 if self.trivial_test:
#                     new_data.pos = 100*torch.ones(data.pos.shape).to(data.pos.device)
#             label = 1
#         else:
#            new_data = data
#            label = 0

#         return new_data, label
    

# UNUSED CLASS - Commented out as it's never used in main.py
# class DetectRotatedModelNetDataset(ModelNet):
#     def __init__(self, root, split="train", transformed_class_balance=0.5, apply_random_rot_frac=0, canonicalize=False, trivial_test=False, fixed_transform=True, fixed_rotation=True, fixed_quaternions=None): #, quat_ids=None):
        
#         # fixed_transform: fix which datapoints are from "transformed" dataset and which stay original
#         # fixed_rotation: whenever a rotation happens, is it going to be the same rotation always for that datapoint, or drawn independently at each query time?

#         super().__init__(root)
#         self.split = split

#         self.apply_random_rot_frac = apply_random_rot_frac
#         print('RANDOM ROT: ', self.apply_random_rot_frac)

#         self.transformed_class_balance = transformed_class_balance

#         # generate random quaternions up here
#         ds_len = super().__len__

#         num_elts = ds_len()

#         if fixed_transform:
#             do_rotation = torch.rand(num_elts) < apply_random_rot_frac
#             self.do_rotation = do_rotation
#             transformed_mask = torch.rand(num_elts) < transformed_class_balance
#             self.transformed_mask = transformed_mask
#         else:
#             self.transformed_mask = None
#             self.do_rotation = None 
#         if fixed_rotation and fixed_quaternions is None:
#           fixed_quaternions = generate_many_random_quaternions(num_elts)

#         self.fixed_quaternions = fixed_quaternions
#         self.fixed_transform = fixed_transform 
#         self.fixed_rotation = fixed_rotation 

#         self.canonicalize = canonicalize # before doing anything, canonicalize the data

#         self.trivial_test = trivial_test


#     def __getitem__(self, idx, verbose=False):
#         data = super().__getitem__(idx)

#         if self.canonicalize:
#             data = canonicalize_molecule(data)

#         if self.fixed_transform:
#             in_transformed_set = self.transformed_mask[idx]
#             do_rotation = self.do_rotation[idx]
#         else:
#             in_transformed_set = (torch.rand(1) < self.transformed_class_balance)
#             do_rotation = (torch.rand(1)) < self.apply_random_rot_frac

#         if in_transformed_set:
#             if do_rotation:
#                 if self.fixed_rotation:
#                     rot_to_apply = self.fixed_quaternions[idx]
#                 else:
#                     rot_to_apply = generate_random_quaternion()
#                 new_data = rotate_molecule(data, rot_to_apply)
#                 if self.trivial_test:
#                     new_data.pos = 100*torch.ones(data.pos.shape).to(data.pos.device)
#             label = 1
#         else:
#            new_data = data
#            label = 0

#         return new_data, label
    
# UNUSED CLASS - Commented out as it's never used in main.py
# class AugmentedQM9Dataset(QM9, BaseDataset):
#     def __init__(self, root, split="train", transformed_class_balance=0.5, apply_random_rot_frac=False, fixed_transform=True, fixed_rotation=True, fixed_quaternions=None): #, quat_ids=None):
#         super().__init__(root)
#         self.split = split

#         self.apply_random_rot_frac = apply_random_rot_frac

#         # generate random quaternions up here
#         ds_len = super().__len__
#         num_elts = ds_len()

#         self.transformed_class_balance = transformed_class_balance
#         self.fixed_rotation = fixed_rotation
#         self.fixed_transform = fixed_transform
#         self.fixed_quaternions = fixed_quaternions
#         if fixed_rotation and self.fixed_quaternions is None:
#            self.fixed_quaternions = generate_many_random_quaternions(ds_len())

#         if self.fixed_transform:
#             do_rotation = torch.rand(num_elts) < apply_random_rot_frac
#             self.do_rotation = do_rotation
#         self.means = self.data.y.mean(dim=0, keepdim=True)
#         self.stds = self.data.y.std(dim=0, keepdim=True)

#     # def normalize(self, arr):
#     #     return normalize_outputs(arr, means=self.means, stds=self.stds)

#     # def unnormalize(self, arr):
#     #     return unnormalize_outputs(arr, means=self.means, stds=self.stds)

#     def __getitem__(self, idx):
#         data = super().__getitem__(idx)

#         if self.fixed_transform:
#             do_rotation = self.do_rotation[idx]
#         else:
#             do_rotation = (torch.rand(1)) < self.apply_random_rot_frac

#         if do_rotation:
#             if self.fixed_rotation:
#                 rot_to_apply = self.fixed_quaternions[idx]
#             else:
#                 rot_to_apply = generate_random_quaternion()
#             data = rotate_molecule(data, rot_to_apply)
#         label = (data.y[0, 4:16] - self.means[0, 4:16]) / self.stds[0, 4:16]
#         return data, label

#     # Optional operator hooks (dataset-specific)
#     @staticmethod
#     def canonicalize_operator(data, idx, dataset_cfg):
#         if getattr(dataset_cfg.augment_args, 'canonicalize_method', None) is not None:
#             method = dataset_cfg.augment_args.canonicalize_method
#         else:
#             method = 'PCA'
#         return canonicalize_molecule(data, method=method)

#     @staticmethod
#     def label_operator(data, dataset_cfg, base_dataset=None, transform_operator=None):
#         # Pass-through; labels computed in __getitem__ for this dataset
#         if isinstance(data, (list, tuple)) and len(data) == 2:
#             return data
#         return data, None

#     @staticmethod
#     def transform_operator(data, idx, dataset_cfg):
#         # Use memoized/randomized rotations consistent with utils
#         fixed_quats = utils.get_fixed_quaternions()
#         if getattr(dataset_cfg, 'randomized_transform', False):
#             return utils.randomized_rotation(data, idx, fixed_quats)
#         return utils.memoized_rotation(data, idx, fixed_quats)


# Classification task, without label change
class AugmentedModelNetDataset(ModelNet, BaseDataset):
    def __init__(self, root, split="train", transformed_class_balance=0.5, apply_random_rot_frac=False, fixed_transform=True, fixed_rotation=True, fixed_quaternions=None): #, quat_ids=None):
        super().__init__(root)
        self.split = split

        self.apply_random_rot_frac = apply_random_rot_frac

        # generate random quaternions up here
        ds_len = super().__len__
        num_elts = ds_len()

        self.transformed_class_balance = transformed_class_balance
        self.fixed_rotation = fixed_rotation
        self.fixed_transform = fixed_transform
        self.fixed_quaternions = fixed_quaternions
        if fixed_rotation and self.fixed_quaternions is None:
           self.fixed_quaternions = generate_many_random_quaternions(ds_len())

        if self.fixed_transform:
            do_rotation = torch.rand(num_elts) < apply_random_rot_frac
            self.do_rotation = do_rotation
        # self.means = self.data.y.mean(dim=0, keepdim=True)
        # self.stds = self.data.y.std(dim=0, keepdim=True)

    # def normalize(self, arr):
    #     return normalize_outputs(arr, means=self.means, stds=self.stds)

    # def unnormalize(self, arr):
    #     return unnormalize_outputs(arr, means=self.means, stds=self.stds)

    def __getitem__(self, idx):
        data = super().__getitem__(idx)

        if self.fixed_transform:
            do_rotation = self.do_rotation[idx]
        else:
            do_rotation = (torch.rand(1)) < self.apply_random_rot_frac

        if do_rotation:
            if self.fixed_rotation:
                rot_to_apply = self.fixed_quaternions[idx]
            else:
                rot_to_apply = generate_random_quaternion()
            data = rotate_molecule(data, rot_to_apply)
        label = data.y
        return data, label

    @staticmethod
    def canonicalize_operator(data, idx, dataset_cfg):
        method = getattr(dataset_cfg.augment_args, 'canonicalize_method', 'PCA')
        return canonicalize_molecule(data, method=method)

    @staticmethod
    def label_operator(data, dataset_cfg, base_dataset=None, transform_operator=None):
        if isinstance(data, (list, tuple)) and len(data) == 2:
            return data
        return data, None

    @staticmethod
    def transform_operator(data, idx, dataset_cfg):
        fixed_quats = utils.get_fixed_quaternions()
        if getattr(dataset_cfg, 'randomized_transform', False):
            return utils.randomized_rotation(data, idx, fixed_quats)
        return utils.memoized_rotation(data, idx, fixed_quats)


# UNUSED CLASS - Commented out as it's never used in main.py
# class DetectRotatedMD17Dataset(MD17, BaseDataset):
#     def __init__(self, root, molecule="aspirin", split="train", rotated_class_balance=0.5, apply_random_rot_frac=False, canonicalize=False):
#         super().__init__(root, name=molecule)
#         self.split = split
#         self.rotated_class_balance = rotated_class_balance
#         self.apply_random_rot_frac = apply_random_rot_frac
#         self.canonicalize = canonicalize

#         # Precompute the dataset with rotations during initialization
#         print('Initializing dataset...')
#         self.preprocessed_data = []
#         for idx in range(super().__len__()):
#             data = super().__getitem__(idx)
#             if self.canonicalize:
#                 data = canonicalize_molecule(data)

#             if torch.rand(1)[0] < self.rotated_class_balance:
#                 if self.apply_random_rot_frac > 0 and torch.rand(1)[0] < self.apply_random_rot_frac:
#                     data = rotate_molecule(data, generate_random_quaternion())
#                     label = 1
#                 else:
#                     label = 0
#             else:
#                 label = 0

#             self.preprocessed_data.append((data, label))
#         print('Dataset initialized!')

#     def __getitem__(self, idx):
#         return self.preprocessed_data[idx]

#     def __len__(self):
#         return len(self.preprocessed_data)

#     @staticmethod
#     def canonicalize_operator(data, idx, dataset_cfg):
#         return data  # not implemented

#     @staticmethod
#     def label_operator(data, dataset_cfg, base_dataset=None, transform_operator=None):
#         if isinstance(data, (list, tuple)) and len(data) == 2:
#             return data
#         return data, None

#     @staticmethod
#     def transform_operator(data, idx, dataset_cfg):
#         fixed_quats = utils.get_fixed_quaternions()
#         if getattr(dataset_cfg, 'randomized_transform', False):
#             return utils.randomized_rotation(data, idx, fixed_quats)
#         return utils.memoized_rotation(data, idx, fixed_quats)
    
# UNUSED CLASS - Commented out as it's never used in main.py
# class AugmentedMD17Dataset(MD17, BaseDataset):
#     def __init__(self, root, split="train", molecule = "aspirin",transformed_class_balance=0.5, apply_random_rot_frac=False, fixed_transform=True, fixed_rotation=True, fixed_quaternions=None): #, quat_ids=None):
#         super().__init__(root,name=molecule)
#         self.split = split
#         self.molecule = molecule
#         self.apply_random_rot_frac = apply_random_rot_frac

#         # generate random quaternions up here
#         ds_len = super().__len__
#         num_elts = ds_len()

#         self.transformed_class_balance = transformed_class_balance
#         self.fixed_rotation = fixed_rotation
#         self.fixed_transform = fixed_transform
#         self.fixed_quaternions = fixed_quaternions
#         if fixed_rotation and self.fixed_quaternions is None:
#            self.fixed_quaternions = generate_many_random_quaternions(ds_len())

#         if self.fixed_transform:
#             do_rotation = torch.rand(num_elts) < apply_random_rot_frac
#             self.do_rotation = do_rotation

#         self.means = self.data.energy.mean(dim=0, keepdim=True)
#         self.stds = self.data.energy.std(dim=0, keepdim=True)

#     #def normalize(self, arr):
#     #    return normalize_outputs(arr, means=self.means, stds=self.stds)

#     #def unnormalize(self, arr):
#     #    return unnormalize_outputs(arr, means=self.means, stds=self.stds)

#     def __getitem__(self, idx):
#         data = super().__getitem__(idx)

#         if self.fixed_transform:
#             do_rotation = self.do_rotation[idx]
#         else:
#             do_rotation = (torch.rand(1)) < self.apply_random_rot_frac

#         if do_rotation:
#             if self.fixed_rotation:
#                 rot_to_apply = self.fixed_quaternions[idx]
#             else:
#                 rot_to_apply = generate_random_quaternion()
#             data = rotate_molecule(data, rot_to_apply)

#         label = (data.energy - self.means) / self.stds 

#         return data, label

#     @staticmethod
#     def canonicalize_operator(data, idx, dataset_cfg):
#         return data  # not implemented for MD17

#     @staticmethod
#     def label_operator(data, dataset_cfg, base_dataset=None, transform_operator=None):
#         if isinstance(data, (list, tuple)) and len(data) == 2:
#             return data
#         return data, None

#     @staticmethod
#     def transform_operator(data, idx, dataset_cfg):
#         fixed_quats = utils.get_fixed_quaternions()
#         if getattr(dataset_cfg, 'randomized_transform', False):
#             return utils.randomized_rotation(data, idx, fixed_quats)
#         return utils.memoized_rotation(data, idx, fixed_quats)

# to edit
class ToyCircleDataset(BaseDataset):
    def __init__(self, root, num_samples=1000, radius=1.0, mode="circle", regen=False):
        """
        Args:
            num_samples (int): Number of points to generate.
            radius (float): Maximum radius for random mode, fixed radius for circular mode.
            mode (str): "circle" to place points on a circle, "random" to spread within radius.
        """
        self.num_samples = num_samples
        self.radius = radius
        self.mode = mode.lower()

        save_name = os.path.join(root, f'toy_circle-mode_{mode}-num_samples_{num_samples}-radius_{radius}.pt')

        if os.path.exists(save_name) and not regen:
            loaded = torch.load(save_name)
            self.data = loaded['data']
            self.labels = loaded['labels']
        else:
            self.data, self.labels = self.generate_data()
            # re-save: 
            self.save(save_name)

    def generate_data(self):
        if self.mode == "circle":
            angles = 2 * np.pi * np.random.rand(self.num_samples)
            x = self.radius * np.cos(angles)
            y = self.radius * np.sin(angles)
        elif self.mode == "random":
            r = self.radius * np.sqrt(np.random.rand(self.num_samples))
            angles = 2 * np.pi * np.random.rand(self.num_samples)
            x = r * np.cos(angles)
            y = r * np.sin(angles)
        else:
            raise ValueError("Mode must be 'circle' or 'random'.")

        points = np.column_stack((x, y))
        labels = (x > 0).astype(int)  # 0 for x < 0, 1 for x > 0
        return torch.tensor(points, dtype=torch.float32), torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

    def save(self, filename):
        torch.save({"data": self.data, "labels": self.labels}, filename)

    # not used??
    @staticmethod
    def load(filename):
        loaded = torch.load(filename)
        dataset = ToyCircleDataset()
        dataset.data = loaded["data"]
        dataset.labels = loaded["labels"]
        dataset.num_samples = len(dataset.data)
        return dataset

    def visualize(self, num_points=500):
        num_points = min(num_points, self.num_samples)
        x, y = self.data[:num_points, 0].numpy(), self.data[:num_points, 1].numpy()
        labels = self.labels[:num_points].numpy()

        plt.figure(figsize=(6, 6))
        plt.scatter(x[labels == 0], y[labels == 0], color='blue', label="Class 0 (x < 0)")
        plt.scatter(x[labels == 1], y[labels == 1], color='red', label="Class 1 (x > 0)")
        plt.axvline(0, color='black', linestyle='--', linewidth=1)  # Decision boundary
        plt.legend()
        plt.title(f"Binary Classification Dataset ({self.mode} mode)")
        plt.show()

    def canonicalize_operator(self, data, idx):
        return utils.canonicalize_toy_circle(data, method=getattr(self.dataset_cfg.augment_args, 'canonicalize_method', 'unit'))

    def label_operator(self, data):
        if isinstance(data, (list, tuple)) and len(data) == 2:
            return data
        return utils.get_label_from_toy_circle_element(data)

    def transform_operator(self, data, idx):
        return (np.random.rand() * data[0], data[1]) if isinstance(data, (list, tuple)) else data


class SwissRollDataset(BaseDataset):
    def __init__(self, root, prob=1.0, z_relate_to_xy=True, max_r=0.1, num_samples=1000, regen=False):
        """
        Args:
            root (str): path to save the data
            prob (float): control the probability of flipping z value
            z_relate_to_xy (bool): if True, flip z value based on radial distance; if False, flip z value randomly
            max_r (float): the maximum radius of the swiss roll
            num_samples (int): the number of points to sample from the swiss roll to construct the dataset
            regen (bool): whether to resample data even if saved data exists
        """
        assert 0 <= prob <= 1
        self.prob = prob
        self.z_relate_to_xy = z_relate_to_xy
        self.max_r = max_r
        self.num_samples = num_samples
        self.num_points = 100000

        save_name = os.path.join(root, f'swiss_roll-prob_{prob}-z_relate_to_xy_{z_relate_to_xy}-num_samples_{num_samples}-max_r_{max_r}.pt')

        # hack to make consistent (HL)
        if self.z_relate_to_xy:
            print('z relates to xy??')
            self.prob = 1 - self.prob

        if os.path.exists(save_name) and not regen:
            loaded = torch.load(save_name)
            self.data = loaded['data']
            self.labels = loaded['labels']
        else:
            self.data, self.labels = self.generate_data()
            self.save(save_name)

    def generate_data(self, plot=True):
        r = np.arange(0, self.max_r, self.max_r/self.num_points)[:self.num_points]
        assert len(r) == self.num_points
        
        theta = 90 * np.pi * r
        yy_1 = 10 * r * np.sin(theta)
        xx_1 = 10 * r * np.cos(theta)
        data_1 = np.stack((xx_1, yy_1, np.ones_like(xx_1) * 0), 1)

        yy_2 = 10 * r * np.sin(theta + 3)
        xx_2 = 10 * r * np.cos(theta + 3)
        data_2 = np.stack((xx_2, yy_2, np.ones_like(xx_2) * 0), 1)

        if self.z_relate_to_xy:
            flip_r = self.prob * self.max_r
            flip_idx = np.where(r >= flip_r)[0]
            data_2[flip_idx, 2] = 1
        else:
            permutation = np.arange(len(r))
            n_chunk = 100
            chunks = np.split(permutation, n_chunk)
            n_flip_chunk = int(n_chunk * self.prob)
            if n_flip_chunk > 0:
                selected_chunk_indices = np.random.choice(len(chunks), n_flip_chunk, replace=False)
                selected_chunks = np.concatenate([chunks[i] for i in selected_chunk_indices])
                data_2[selected_chunks, 2] = 1

        data_1 = torch.tensor(data_1)
        label_1 = torch.ones(data_1.shape[0]) * 0
        data_2 = torch.tensor(data_2)
        label_2 = torch.ones(data_2.shape[0]) * 1

        #breakpoint()

        
        if plot:
            fig = plt.figure(dpi=300, figsize=(5, 5))
            plt.plot(data_1[:, 0], data_1[:, 1], 'o', color='orange', markersize=0.1)
            plt.plot(data_2[:, 0], data_2[:, 1], 'o', color='blue', markersize=0.1)
            plt.tight_layout()
            plt.savefig("swiss_roll_2d.png")
            plt.show()

            fig = plt.figure(dpi=300)
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(data_1[:, 0], data_1[:, 1], data_1[:, 2], color='orange', s=0.1)
            ax.scatter(data_2[:, 0], data_2[:, 1], data_2[:, 2], color='blue', s=0.1)
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.set_zlabel('z')
            ax.set_xticks(np.linspace(-self.max_r*10, self.max_r*10, 5))
            ax.set_yticks(np.linspace(-self.max_r*10, self.max_r*10, 5))
            ax.set_zticks([0, 1])
            ax.set_xlim(-self.max_r*10, self.max_r*10)
            ax.set_ylim(-self.max_r*10, self.max_r*10)
            plt.tight_layout()
            plt.savefig("swiss_roll_3d.png")
            plt.show()


        data = torch.cat([data_1, data_2], dim=0).float()
        label = torch.cat([label_1, label_2], dim=0).long()

        permutation = torch.tensor(np.random.permutation(data.shape[0]))
        data = data[permutation]
        label = label[permutation]

        data = data[:self.num_samples]
        label = label[:self.num_samples]
        
        return data, label

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

    def save(self, filename):
        torch.save({"data": self.data, "labels": self.labels}, filename)

    @staticmethod
    def load(filename):
        loaded = torch.load(filename)
        dataset = SwissRollDataset.__new__(SwissRollDataset)
        dataset.data = loaded["data"]
        dataset.labels = loaded["labels"]
        return dataset

    def canonicalize_operator(self, data, idx):
        return utils.canonicalize_swiss_roll(data, method=getattr(self.dataset_cfg.augment_args, 'canonicalize_method', 'unit'))

    def label_operator(self, data):
        if isinstance(data, (list, tuple)) and len(data) == 2:
            return data
        return utils.get_label_from_swiss_roll_element(data)

    def transform_operator(self, data, idx):
        return utils.transform_swiss_roll(data, idx)


class GaussianDataset(BaseDataset):
    """
    Dataset that samples from a multivariate Gaussian distribution.
    
    The mean and covariance can be:
    - Randomly generated (if mean_file and cov_file are None)
    - Loaded from files (if mean_file and cov_file are provided)
    """
    def __init__(self, root, dim=3, num_samples=1000, mean=None, cov=None, 
                 mean_file=None, cov_file=None, seed=42, regen=False,
                 cache_rotations=False, num_cached_rotations=None,
                 rotation_cache_file=None, cache_permutations=False,
                 num_cached_permutations=None, permutation_cache_file=None,
                 num_permute_dimensions=None, transform_method='rotate'):
        """
        Args:
            root (str): Directory to save/load the dataset
            dim (int): Dimension of the multivariate Gaussian
            num_samples (int): Number of samples to generate
            mean (torch.Tensor, optional): Mean vector (dim,). If None, will be randomly generated or loaded from file
            cov (torch.Tensor, optional): Covariance matrix (dim, dim). If None, will be randomly generated or loaded from file
            mean_file (str, optional): Path to file containing mean vector (saved as .pt or .npy)
            cov_file (str, optional): Path to file containing covariance matrix (saved as .pt or .npy)
            seed (int): Random seed for reproducibility
            regen (bool): Whether to regenerate data even if saved data exists
            cache_rotations (bool): If True, pre-generate and cache rotation matrices for efficiency
            num_cached_rotations (int, optional): Number of rotation matrices to cache. 
                If None, defaults to num_samples. Only used if cache_rotations=True.
            rotation_cache_file (str, optional): Path to save/load cached rotation matrices.
                Defaults to a file under `root` if not provided.
            cache_permutations (bool): If True, pre-generate and cache permutation matrices for efficiency
            num_cached_permutations (int, optional): Number of permutation matrices to cache.
                If None, defaults to num_samples. Only used if cache_permutations=True.
            permutation_cache_file (str, optional): Path to save/load cached permutation matrices.
                Defaults to a file under `root` if not provided.
            num_permute_dimensions (int, optional): Number of dimensions to permute (defaults to 300).
                Only used if transform_method='permute'.
            transform_method (str): Transformation method to use. Options: 'rotate' or 'permute'.
        """
        super().__init__()
        self.dim = dim
        self.num_samples = num_samples
        self.seed = seed
        self.cache_rotations = cache_rotations
        self.num_cached_rotations = num_cached_rotations if num_cached_rotations is not None else num_samples
        self.rotation_cache_file = rotation_cache_file
        self.cache_permutations = cache_permutations
        self.num_cached_permutations = num_cached_permutations if num_cached_permutations is not None else num_samples
        self.permutation_cache_file = permutation_cache_file
        self.num_permute_dimensions = num_permute_dimensions if num_permute_dimensions is not None else 300
        self.transform_method = transform_method
        
        # Validate num_permute_dimensions
        if self.transform_method == 'permute':
            if self.num_permute_dimensions > self.dim:
                raise ValueError(f"num_permute_dimensions ({self.num_permute_dimensions}) cannot exceed dim ({self.dim})")
            if self.num_permute_dimensions < 1:
                raise ValueError(f"num_permute_dimensions ({self.num_permute_dimensions}) must be at least 1")
        
        # Set random seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Load or generate mean
        if mean_file is not None:
            if mean_file.endswith('.pt'):
                self.mean = torch.load(mean_file)
            elif mean_file.endswith('.npy'):
                self.mean = torch.from_numpy(np.load(mean_file)).float()
            else:
                raise ValueError(f"Unsupported file format for mean_file: {mean_file}")
        elif mean is not None:
            self.mean = mean if isinstance(mean, torch.Tensor) else torch.tensor(mean, dtype=torch.float32)
        else:
            # Generate zero mean
            self.mean = torch.zeros(dim) #torch.randn(dim) * 2.0  # Scale by 2 for reasonable range
        
        # Load or generate covariance
        if cov_file is not None:
            if cov_file.endswith('.pt'):
                self.cov = torch.load(cov_file)
            elif cov_file.endswith('.npy'):
                self.cov = torch.from_numpy(np.load(cov_file)).float()
            elif cov_file.endswith('.pkl'):
                with open(cov_file, 'rb') as f:
                    out = pickle.load(f)
                if type(out) is np.ndarray or type(out) is torch.Tensor:
                    self.cov = out
                else:
                    self.cov = out['Sigma']
            else:
                raise ValueError(f"Unsupported file format for cov_file: {cov_file}")
        elif cov is not None:
            self.cov = cov if isinstance(cov, torch.Tensor) else torch.tensor(cov, dtype=torch.float32)
        else:
            # Generate random positive definite covariance matrix
            A = torch.randn(dim, dim)
            self.cov = A @ A.T + torch.eye(dim) * 0.1  # Ensure positive definite
        
        # Ensure mean and cov have correct shapes
        if self.mean.dim() == 0:
            self.mean = self.mean.unsqueeze(0)
        if self.mean.shape[0] != dim:
            raise ValueError(f"Mean dimension mismatch: expected {dim}, got {self.mean.shape[0]}")
        if self.cov.shape != (dim, dim):
            raise ValueError(f"Covariance shape mismatch: expected ({dim}, {dim}), got {self.cov.shape}")
        
        # Create save name based on parameters
        mean_str = f"mean_file_{os.path.basename(mean_file)}" if mean_file else "mean_random"
        cov_str = f"cov_file_{os.path.basename(cov_file)}" if cov_file else "cov_random"
        save_name = os.path.join(root, f'gaussian-dim_{dim}-num_samples_{num_samples}-seed_{seed}-{mean_str}-{cov_str}.pt')
        
        if os.path.exists(save_name) and not regen:
            loaded = torch.load(save_name, weights_only=False)
            self.data = loaded['data']
            self.labels = loaded.get('labels', None)  # Labels may not exist for detection tasks
            self.mean = loaded.get('mean', self.mean)
            self.cov = loaded.get('cov', self.cov)
        else:
            self.data, self.labels = self.generate_data()
            self.save(save_name)
        
        # Cache rotation matrices if requested
        self.rotations = None
        if self.cache_rotations:
            default_cache_name = f'gaussian-rotations-dim_{dim}-numrot_{self.num_cached_rotations}-seed_{seed}.pt'
            cache_path = self.rotation_cache_file or os.path.join(root, default_cache_name)
            cache_dir = os.path.dirname(cache_path)
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)

            if os.path.exists(cache_path) and not regen:
                print(f"Loading cached rotations from {cache_path}")
                self.rotations = torch.load(cache_path, map_location='cpu')
            else:
                print(f"Pre-generating {self.num_cached_rotations} rotation matrices for caching...")
                self.rotations = self._generate_rotation_matrices(self.num_cached_rotations)
                torch.save(self.rotations, cache_path)
                print(f"Rotation matrices cached at {cache_path}.")
        
        # Cache permutation matrices if requested
        self.permutations = None
        if self.cache_permutations:
            default_cache_name = f'gaussian-permutations-dim_{dim}-numperm_{self.num_permute_dimensions}-numcached_{self.num_cached_permutations}-seed_{seed}.pt'
            cache_path = self.permutation_cache_file or os.path.join(root, default_cache_name)
            cache_dir = os.path.dirname(cache_path)
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)

            if os.path.exists(cache_path) and not regen:
                print(f"Loading cached permutations from {cache_path}")
                self.permutations = torch.load(cache_path, map_location='cpu')
            else:
                print(f"Pre-generating {self.num_cached_permutations} permutation matrices for caching...")
                self.permutations = self._generate_permutation_matrices(self.num_cached_permutations)
                torch.save(self.permutations, cache_path)
                print(f"Permutation matrices cached at {cache_path}.")
    
    def _generate_rotation_matrix(self, idx):
        """
        Generate a single n-dimensional rotation matrix deterministically based on idx.
        
        Args:
            idx (int): Index to use for deterministic generation
            
        Returns:
            torch.Tensor: n×n rotation matrix
        """
        # Use a seed derived from idx to ensure reproducibility
        np.random.seed(self.seed + idx)
        torch.manual_seed(self.seed + idx)
        
        # Handle special cases
        if self.dim == 1:
            # 1D rotation is just a sign flip
            return torch.tensor([[1.0 if (self.seed + idx) % 2 == 0 else -1.0]])
        else:
            # Generate random n×n matrix
            random_matrix = torch.randn(self.dim, self.dim)
            
            # Perform QR decomposition to get orthogonal matrix
            q, r = torch.linalg.qr(random_matrix)
            
            # Ensure determinant is 1 (proper rotation, not reflection)
            det = torch.det(q)
            if det < 0:
                # Flip the sign of the last column to make determinant +1
                q[:, -1] *= -1
            
            return q
    
    def _generate_rotation_matrices(self, num_rotations):
        """
        Generate multiple rotation matrices for caching.
        
        Args:
            num_rotations (int): Number of rotation matrices to generate
            
        Returns:
            torch.Tensor: Stack of rotation matrices, shape (num_rotations, dim, dim)
        """
        rotations = []
        for i in tqdm(range(num_rotations)):
            rotation = self._generate_rotation_matrix(i)
            rotations.append(rotation)
        return torch.stack(rotations)
    
    def _generate_permutation_matrix(self, idx):
        """
        Generate a single permutation matrix deterministically based on idx.
        The permutation matrix permutes the first num_permute_dimensions coordinates.
        
        Args:
            idx (int): Index to use for deterministic generation
            
        Returns:
            torch.Tensor: dim×dim permutation matrix (identity for dimensions beyond num_permute_dimensions)
        """
        # Use a seed derived from idx to ensure reproducibility
        np.random.seed(self.seed + idx)
        torch.manual_seed(self.seed + idx)
        
        # Create identity matrix
        perm_matrix = torch.eye(self.dim, dtype=torch.float32)
        
        # Generate random permutation of first num_permute_dimensions indices
        perm_indices = torch.randperm(self.num_permute_dimensions)
        
        # Apply permutation to the first num_permute_dimensions rows and columns
        # This creates a permutation matrix that swaps the first num_permute_dimensions coordinates
        perm_matrix[:self.num_permute_dimensions, :self.num_permute_dimensions] = torch.eye(self.num_permute_dimensions)[perm_indices]
        
        return perm_matrix
    
    def _generate_permutation_matrices(self, num_permutations):
        """
        Generate multiple permutation matrices for caching.
        
        Args:
            num_permutations (int): Number of permutation matrices to generate
            
        Returns:
            torch.Tensor: Stack of permutation matrices, shape (num_permutations, dim, dim)
        """
        permutations = []
        for i in tqdm(range(num_permutations)):
            permutation = self._generate_permutation_matrix(i)
            permutations.append(permutation)
        return torch.stack(permutations)
    
    def generate_data(self):
        """Generate samples from the multivariate Gaussian distribution."""
        # Convert to numpy for scipy.stats.multivariate_normal
        mean_np = np.array(self.mean)
        cov_np = np.array(self.cov)
        
        # Generate samples
        from scipy.stats import multivariate_normal
        samples = multivariate_normal.rvs(mean=mean_np, cov=cov_np, size=self.num_samples)
        
        # Convert to torch tensor
        data = torch.tensor(samples, dtype=torch.float32)
        
        # For detection tasks, labels are not needed (will be generated by MetaDetectionDataset)
        # For other tasks, we could add labels here if needed
        labels = None
        
        return data, labels
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Return just the data point (no label for detection tasks)
        # The label will be added by MetaDetectionDataset for detection tasks
        return self.data[idx]
    
    def save(self, filename):
        """Save the dataset to disk."""
        save_dict = {
            'data': self.data,
            'mean': self.mean,
            'cov': self.cov
        }
        if self.labels is not None:
            save_dict['labels'] = self.labels
        torch.save(save_dict, filename)
    
    def transform_operator(self, data, idx):
        """
        Apply a transformation to the data (rotation or permutation).
        For detection tasks, this will be used to create transformed samples.
        
        Supports:
        - Rotation: Works for arbitrary n-dimensional data by generating an n×n rotation matrix.
        - Permutation: Randomly permutes the first num_permute_dimensions coordinates.
        
        Uses cached transformation matrices if available, otherwise generates on-the-fly.
        """
        # Handle both tuple (data, label) and tensor inputs
        if isinstance(data, (list, tuple)) and len(data) == 2:
            coords, label = data
        else:
            coords = data
            label = None
        
        # Ensure coords is a tensor
        if not isinstance(coords, torch.Tensor):
            coords = torch.tensor(coords, dtype=torch.float32)
        
        # Check transform method from config (preferred) or fall back to instance variable
        transform_method = self.transform_method  # default from initialization
        if hasattr(self, 'dataset_cfg') and self.dataset_cfg is not None:
            transform_method_args = getattr(self.dataset_cfg.augment_args, 'transform_method_args', None)
            if transform_method_args is not None:
                transform_method = getattr(transform_method_args, 'method', self.transform_method)
        
        # Apply transformation based on transform_method
        if transform_method == 'permute':
            # Use cached permutation matrix if available, otherwise generate on-the-fly
            if self.permutations is not None and len(self.permutations) > 0:
                # Choose a random permutation matrix from the cached list
                perm_matrix = self.permutations[torch.randint(0, len(self.permutations), (1,)).item()]
                # Ensure permutation matrix is on the same device as coords
                if perm_matrix.device != coords.device:
                    perm_matrix = perm_matrix.to(coords.device)
            else:
                # Generate permutation matrix on-the-fly (fallback if cache not available)
                perm_matrix = self._generate_permutation_matrix(idx)
                # Ensure permutation matrix is on the same device as coords
                if not isinstance(perm_matrix, torch.Tensor):
                    perm_matrix = torch.tensor(perm_matrix, dtype=torch.float32)
                if perm_matrix.device != coords.device:
                    perm_matrix = perm_matrix.to(coords.device)
            
            # Apply permutation: P @ coords
            transformed_data = perm_matrix @ coords
        else:
            # Default to rotation
            # Use cached rotation matrix if available, otherwise generate on-the-fly
            if self.rotations is not None and len(self.rotations) > 0:
                # Choose a random rotation matrix from the cached list
                rotation_matrix = self.rotations[torch.randint(0, len(self.rotations), (1,)).item()]
                # Ensure rotation matrix is on the same device as coords
                if rotation_matrix.device != coords.device:
                    rotation_matrix = rotation_matrix.to(coords.device)
            else:
                # Generate rotation matrix on-the-fly (fallback if cache not available or idx out of range)
                rotation_matrix = self._generate_rotation_matrix(idx)
                # Ensure rotation matrix is on the same device as coords
                if not isinstance(rotation_matrix, torch.Tensor):
                    rotation_matrix = torch.tensor(rotation_matrix, dtype=torch.float32)
                if rotation_matrix.device != coords.device:
                    rotation_matrix = rotation_matrix.to(coords.device)
            
            # Apply rotation: R @ coords
            transformed_data = rotation_matrix @ coords
        
        # Return in the same format as input
        if label is not None:
            return transformed_data, label
        else:
            return transformed_data
    
    def label_operator(self, data):
        """Label operator - not used for detection tasks."""
        # For detection tasks, label_operator is None
        # For other tasks, this could return labels if needed
        return data, None


# =============================================================================
# DATASET REGISTRY PATTERN
# =============================================================================
# This section implements a registry pattern to simplify dataset management
# and eliminate the large if/elif chains in main.py

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional
import torch.nn as nn
import torch_geometric.transforms as T
from torchvision import transforms
from torchvision.transforms import functional as F
import torchvision
from pathlib import Path
import os

class DatasetConfig(ABC):
    """Base class for dataset configurations that encapsulates all dataset-specific logic."""
    
    @abstractmethod
    def create_dataset(self, dataset_dir: str, cfg: Any) -> Tuple[Any, Optional[Any], Optional[Any]]:
        """
        Create the base dataset and return (dataset, means, stds).
        
        Args:
            dataset_dir: Directory where dataset is stored
            cfg: Configuration object
            
        Returns:
            Tuple of (base_dataset, means, stds)
        """
        pass
    
    @abstractmethod
    def get_criterion(self, task: str, dataset_cfg: Any, means=None, stds=None) -> nn.Module:
        """Get the loss criterion for this dataset and task."""
        pass
    
    @abstractmethod
    def get_aux_criteria(self, task: str, dataset_cfg: Any, means=None, stds=None) -> Dict[str, callable]:
        """Get auxiliary criteria for this dataset and task."""
        pass
    
    @abstractmethod
    def get_split_function(self, dataset_name: str, dataset_cfg: Any) -> str:
        """Get the appropriate split function name."""
        pass
    
    def print_dataset_stats(self, means, stds, dataset_cfg):
        """Print dataset statistics if available."""
        if means is not None and stds is not None:
            val = means[0]
            formatted_means = ", ".join(f"{x:.2f}" for x in val)
            val = stds[0]
            formatted_stds = ", ".join(f"{x:.2f}" for x in val)
            print('means', formatted_means)
            print('stds', formatted_stds)


class QM9DatasetConfig(DatasetConfig):
    """Configuration for QM9 datasets (including local and atomic variants)."""
    
    def create_dataset(self, dataset_dir: str, cfg: Any) -> Tuple[Any, Optional[Any], Optional[Any]]:
        dataset_cfg = cfg.dataset
        dset_name = dataset_cfg.name
        
        if 'local' in dset_name:
            print('dataset_dir', dataset_dir)
            base_dataset = EfficientLocalQM9(root=dataset_dir, specific_file=dataset_cfg.specific_file)
            print(f'done. base_dataset has length {len(base_dataset)}. loaded from {dataset_cfg.specific_file}. now about to get means')
            means, stds = utils.get_qm9_means_stds(base_dataset, dataset_cfg.target)
            print('done')
        elif 'atomic' in dset_name:
            p = Path(dataset_dir)
            dataset_dir = p.with_name(p.name + '_atomic')
            os.makedirs(dataset_dir, exist_ok=True)
            base_dataset = QM9AtomicPyG(dataset_dir, dataset_cfg, dataset_cfg.target)
            means, stds = utils.get_qm9_atomic_means_stds(base_dataset, dataset_cfg.target)
        else:
            base_dataset = QM9Wrapper(dataset_dir, dataset_cfg, dataset_cfg.target)
            means, stds = utils.get_qm9_means_stds(base_dataset, dataset_cfg.target)
        
        return base_dataset, means, stds
    
    def get_criterion(self, task: str, dataset_cfg: Any, means=None, stds=None) -> nn.Module:
        if task == 'predict_g':
            angle_loss = lambda outputs, targets: utils.rotation_error(outputs, targets, to_float=False)
            if hasattr(dataset_cfg, 'angle_loss') and dataset_cfg.angle_loss:
                return angle_loss
        return nn.MSELoss()
    
    def get_aux_criteria(self, task: str, dataset_cfg: Any, means=None, stds=None) -> Dict[str, callable]:
        if task == 'predict_g':
            return {
                'MAE': lambda outputs, targets: utils.qm9_regression_mae(outputs, targets, means=None, stds=None, normalize=False),
                'rot_angle': lambda outputs, targets: utils.rotation_error(outputs, targets, to_float=True)
            }
        else:
            return {'MAE': lambda outputs, targets: utils.qm9_regression_mae(outputs, targets, means[:, :], stds[:, :])}
    
    def get_split_function(self, dataset_name: str, dataset_cfg: Any) -> str:
        if 'local' not in dataset_name and hasattr(dataset_cfg.split_args, 'split_type') and 'anderson' in dataset_cfg.split_args.split_type:
            return 'anderson'
        return 'standard'


class ModelNetDatasetConfig(DatasetConfig):
    """Configuration for ModelNet datasets."""
    
    def create_dataset(self, dataset_dir: str, cfg: Any) -> Tuple[Any, Optional[Any], Optional[Any]]:
        dataset_cfg = cfg.dataset
        transform = T.Compose([
            T.NormalizeScale(),        
            T.SamplePoints(dataset_cfg.num_sample_points, include_normals=False),      
        ])
        base_dataset = ModelNetDataset(root=dataset_dir, name=dataset_cfg.mol_name, transform=transform, classes=dataset_cfg.classes)
        print(len(base_dataset))
        return base_dataset, None, None
    
    def get_criterion(self, task: str, dataset_cfg: Any, means=None, stds=None) -> nn.Module:
        return nn.CrossEntropyLoss()
    
    def get_aux_criteria(self, task: str, dataset_cfg: Any, means=None, stds=None) -> Dict[str, callable]:
        if task == 'classification':
            aux_criteria = {
                'accuracy': lambda outputs, targets: 100 * (outputs.argmax(1) == targets).sum().item() / targets.size(0),
            }
            # Add per-class accuracy
            for label in range(dataset_cfg.num_classes):
                aux_criteria[f'accuracy_per_class_{label}'] = lambda outputs, targets, label=label: (
                    100 * ((outputs.argmax(1) == targets) & (targets == label)).sum().item() / (targets == label).sum().item()
                    if (targets == label).sum().item() > 0 else 0.0
                )
            return aux_criteria
        else:
            return {'accuracy': lambda outputs, targets: (outputs.argmax(1) == targets).sum().item() / (targets.size(0))}
    
    def get_split_function(self, dataset_name: str, dataset_cfg: Any) -> str:
        return 'standard'


class QM7DatasetConfig(DatasetConfig):
    """Configuration for QM7 datasets."""
    
    def create_dataset(self, dataset_dir: str, cfg: Any) -> Tuple[Any, Optional[Any], Optional[Any]]:
        dataset_cfg = cfg.dataset
        base_dataset = QM7TensorDataset(file_dir=dataset_dir, filter_polar=dataset_cfg.filter_polar)
        means, stds = utils.get_qm7_means_stds(base_dataset, dataset_cfg.target)
        return base_dataset, means, stds
    
    def get_criterion(self, task: str, dataset_cfg: Any, means=None, stds=None) -> nn.Module:
        return nn.MSELoss()
    
    def get_aux_criteria(self, task: str, dataset_cfg: Any, means=None, stds=None) -> Dict[str, callable]:
        target = dataset_cfg.target
        
        if target == 'dipole':
            return {
                'MAE_x': lambda outputs, targets: utils.qm7_regression_mae(outputs, targets, means, stds)[0].item(),
                'MAE_y': lambda outputs, targets: utils.qm7_regression_mae(outputs, targets, means, stds)[1].item(),
                'MAE_z': lambda outputs, targets: utils.qm7_regression_mae(outputs, targets, means, stds)[2].item(),
                'MAE_mean_component': lambda outputs, targets: torch.mean(utils.qm7_regression_mae(outputs, targets, means, stds)).item(),
                'MAE_vector_norm': lambda outputs, targets: torch.mean(torch.norm(outputs - targets, dim=1)).item()
            }
        elif target == 'alpha_tensor' or target == 'quadrupole':
            return {
                'MAE_xx': lambda outputs, targets: utils.qm7_regression_mae(outputs, targets, means, stds, from_irreps=True)[0].item(),
                'MAE_yy': lambda outputs, targets: utils.qm7_regression_mae(outputs, targets, means, stds, from_irreps=True)[1].item(),
                'MAE_zz': lambda outputs, targets: utils.qm7_regression_mae(outputs, targets, means, stds, from_irreps=True)[2].item(),
                'MAE_xy': lambda outputs, targets: utils.qm7_regression_mae(outputs, targets, means, stds, from_irreps=True)[3].item(),
                'MAE_xz': lambda outputs, targets: utils.qm7_regression_mae(outputs, targets, means, stds, from_irreps=True)[4].item(),
                'MAE_yz': lambda outputs, targets: utils.qm7_regression_mae(outputs, targets, means, stds, from_irreps=True)[5].item(),
                'MAE_mean_component': lambda outputs, targets: torch.mean(utils.qm7_regression_mae(outputs, targets, means, stds, from_irreps=True)).item(),
                'MAE_tensor_norm': lambda outputs, targets: torch.mean(torch.norm(utils.get_e3nn_matrix(outputs, outputs.device, to_irreps=False) - utils.get_e3nn_matrix(targets, targets.device, to_irreps=False), dim=1)).item()
            }
        elif target == 'alpha_iso' or target == 'alpha_aniso':
            return {
                'MAE': lambda outputs, targets: utils.qm7_regression_mae(outputs, targets, means[:, :], stds[:, :], target_type="alpha_iso").item()
            }
        else:
            return {'MAE': lambda outputs, targets: utils.qm7_regression_mae(outputs, targets, means, stds)}
    
    def get_split_function(self, dataset_name: str, dataset_cfg: Any) -> str:
        return 'standard'


class MD17DatasetConfig(DatasetConfig):
    """Configuration for MD17 datasets."""
    
    def create_dataset(self, dataset_dir: str, cfg: Any) -> Tuple[Any, Optional[Any], Optional[Any]]:
        dataset_cfg = cfg.dataset
        base_dataset = MD17(root=dataset_dir, name=dataset_cfg.mol_name)
        return base_dataset, None, None
    
    def get_criterion(self, task: str, dataset_cfg: Any, means=None, stds=None) -> nn.Module:
        return nn.MSELoss()
    
    def get_aux_criteria(self, task: str, dataset_cfg: Any, means=None, stds=None) -> Dict[str, callable]:
        return {'MAE': lambda outputs, targets: torch.mean(torch.abs(outputs - targets)).item()}
    
    def get_split_function(self, dataset_name: str, dataset_cfg: Any) -> str:
        return 'standard'


class OC20DatasetConfig(DatasetConfig):
    """Configuration for OC20 datasets."""
    
    def create_dataset(self, dataset_dir: str, cfg: Any) -> Tuple[Any, Optional[Any], Optional[Any]]:
        from fairchem.core.datasets import LmdbDataset
        base_dataset = LmdbDataset({'src': dataset_dir + '/s2ef/200k/train/'})
        return base_dataset, None, None
    
    def get_criterion(self, task: str, dataset_cfg: Any, means=None, stds=None) -> nn.Module:
        return nn.MSELoss()
    
    def get_aux_criteria(self, task: str, dataset_cfg: Any, means=None, stds=None) -> Dict[str, callable]:
        return {'MAE': lambda outputs, targets: torch.mean(torch.abs(outputs - targets)).item()}
    
    def get_split_function(self, dataset_name: str, dataset_cfg: Any) -> str:
        return 'standard'


class ToyCircleDatasetConfig(DatasetConfig):
    """Configuration for ToyCircle datasets."""
    
    def create_dataset(self, dataset_dir: str, cfg: Any) -> Tuple[Any, Optional[Any], Optional[Any]]:
        base_dataset = ToyCircleDataset(root=dataset_dir, num_samples=cfg.dataset.num_samples_base, mode="circle")
        return base_dataset, None, None
    
    def get_criterion(self, task: str, dataset_cfg: Any, means=None, stds=None) -> nn.Module:
        return nn.CrossEntropyLoss()
    
    def get_aux_criteria(self, task: str, dataset_cfg: Any, means=None, stds=None) -> Dict[str, callable]:
        return {'accuracy': lambda outputs, targets: (outputs.argmax(1) == targets).sum().item() / (targets.size(0))}
    
    def get_split_function(self, dataset_name: str, dataset_cfg: Any) -> str:
        return 'standard'


class SwissRollDatasetConfig(DatasetConfig):
    """Configuration for SwissRoll datasets."""
    
    def create_dataset(self, dataset_dir: str, cfg: Any) -> Tuple[Any, Optional[Any], Optional[Any]]:
        base_dataset = SwissRollDataset(
            root=dataset_dir, 
            num_samples=cfg.dataset.num_samples_base, 
            prob=cfg.dataset.prob, 
            z_relate_to_xy=cfg.dataset.z_relate_to_xy, 
            max_r=cfg.dataset.max_r, 
            regen=cfg.dataset.regen
        )
        return base_dataset, None, None
    
    def get_criterion(self, task: str, dataset_cfg: Any, means=None, stds=None) -> nn.Module:
        return nn.CrossEntropyLoss()
    
    def get_aux_criteria(self, task: str, dataset_cfg: Any, means=None, stds=None) -> Dict[str, callable]:
        return {'accuracy': lambda outputs, targets: (outputs.argmax(1) == targets).sum().item() / (targets.size(0))}
    
    def get_split_function(self, dataset_name: str, dataset_cfg: Any) -> str:
        return 'standard'


class GaussianDatasetConfig(DatasetConfig):
    """Configuration for Gaussian datasets."""
    
    def create_dataset(self, dataset_dir: str, cfg: Any) -> Tuple[Any, Optional[Any], Optional[Any]]:
        dataset_cfg = cfg.dataset
        kwargs = {}
        
        # Extract parameters from config
        kwargs['dim'] = getattr(dataset_cfg, 'dim', 3)
        kwargs['num_samples'] = getattr(dataset_cfg, 'num_samples_base', 1000)
        kwargs['seed'] = getattr(dataset_cfg, 'seed', 42)
        kwargs['regen'] = getattr(dataset_cfg, 'regen', False)
        
        # Handle rotation caching parameters
        kwargs['cache_rotations'] = getattr(dataset_cfg, 'cache_rotations', False)
        kwargs['num_cached_rotations'] = getattr(dataset_cfg, 'num_cached_rotations', None)
        kwargs['rotation_cache_file'] = getattr(dataset_cfg, 'rotation_cache_file', None)
        
        # Handle transform method and permutation parameters from augment_args.transform_method_args
        transform_method = 'rotate'  # default
        if hasattr(dataset_cfg, 'augment_args') and hasattr(dataset_cfg.augment_args, 'transform_method_args'):
            transform_method_args = dataset_cfg.augment_args.transform_method_args
            transform_method = getattr(transform_method_args, 'method', 'rotate')
            kwargs['transform_method'] = transform_method
            
            if transform_method == 'permute':
                kwargs['cache_permutations'] = getattr(transform_method_args, 'cache_permutations', False)
                kwargs['num_cached_permutations'] = getattr(transform_method_args, 'num_cached_permutations', None)
                kwargs['permutation_cache_file'] = getattr(transform_method_args, 'permutation_cache_file', None)
                kwargs['num_permute_dimensions'] = getattr(transform_method_args, 'num_permute_dimensions', 300)
            else:
                kwargs['cache_permutations'] = False
                kwargs['num_cached_permutations'] = None
                kwargs['permutation_cache_file'] = None
                kwargs['num_permute_dimensions'] = None
        else:
            kwargs['transform_method'] = transform_method
            kwargs['cache_permutations'] = False
            kwargs['num_cached_permutations'] = None
            kwargs['permutation_cache_file'] = None
            kwargs['num_permute_dimensions'] = None
        
        # Handle mean and covariance
        if hasattr(dataset_cfg, 'mean_file') and dataset_cfg.mean_file is not None:
            kwargs['mean_file'] = dataset_cfg.mean_file
        elif hasattr(dataset_cfg, 'mean') and dataset_cfg.mean is not None:
            kwargs['mean'] = torch.tensor(dataset_cfg.mean, dtype=torch.float32)
        
        if hasattr(dataset_cfg, 'cov_file') and dataset_cfg.cov_file is not None:
            kwargs['cov_file'] = dataset_cfg.cov_file
        elif hasattr(dataset_cfg, 'cov') and dataset_cfg.cov is not None:
            kwargs['cov'] = torch.tensor(dataset_cfg.cov, dtype=torch.float32)
        
        base_dataset = GaussianDataset(root=dataset_dir, **kwargs)
        return base_dataset, None, None
    
    def get_criterion(self, task: str, dataset_cfg: Any, means=None, stds=None) -> nn.Module:
        if task == 'detect_transform':
            return nn.CrossEntropyLoss()
        else:
            return nn.MSELoss()
    
    def get_aux_criteria(self, task: str, dataset_cfg: Any, means=None, stds=None) -> Dict[str, callable]:
        if task == 'detect_transform':
            return {'accuracy': lambda outputs, targets: (outputs.argmax(1) == targets).sum().item() / (targets.size(0))}
        else:
            return {'MAE': lambda outputs, targets: torch.mean(torch.abs(outputs - targets)).item()}
    
    def get_split_function(self, dataset_name: str, dataset_cfg: Any) -> str:
        return 'standard'


class MNISTDataset(BaseDataset):
    """
    Wrapper for MNIST dataset that provides transform_operator for rotation augmentation.
    """
    def __init__(self, dataset_dir: str, dataset_cfg=None, train=True, download=True):
        super().__init__(dataset_cfg=dataset_cfg)
        mnist_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))  # mean and std for MNIST
        ])

        self.dataset_cfg = dataset_cfg

        if torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')

        self.base_dataset = torchvision.datasets.MNIST(
            root=dataset_dir, 
            train=train, 
            download=download, 
            transform=mnist_transform
        )
        # Pre-compute fixed rotations for deterministic transforms
        self.rotation_angles = [0, 90, 180, 270]
        
        # Pre-rotate specific classes if specified in mnist_args
        self.pre_rotated_data = None
        if self.dataset_cfg is not None and hasattr(self.dataset_cfg, 'mnist_args'):
            mnist_args = self.dataset_cfg.mnist_args
            print('mnist_args', mnist_args)
            if hasattr(mnist_args, 'rotate_classes') and mnist_args.rotate_classes is not None:
                print('mnist_args.rotate_classes', mnist_args.rotate_classes, type(mnist_args.rotate_classes))
                print(list(mnist_args.rotate_classes))
                mnist_args.rotate_classes = list(mnist_args.rotate_classes)
                print('type(mnist_args.rotate_classes) is list', type(mnist_args.rotate_classes) is list)
                print(type(mnist_args.rotate_classes))
                print('len(mnist_args.rotate_classes)', len(mnist_args.rotate_classes))
                rotate_classes = list(mnist_args.rotate_classes)
                print('rotate_classes', rotate_classes)
                if len(rotate_classes)>0:
                    if not isinstance(rotate_classes, list):
                        rotate_classes = [rotate_classes]
                    print(f"Pre-rotating MNIST classes {rotate_classes} by random angles (0, 90, 180, or 270 degrees)...")
                    self._pre_rotate_classes(rotate_classes)
                    print("Pre-rotation complete.")

        if self.dataset_cfg.augment_args.do_augment and self.dataset_cfg.augment_args.transform>0.0 and hasattr(self.dataset_cfg.augment_args, 'transform_method_args') and self.dataset_cfg.augment_args.transform_method_args.method == 'rotate_selectively':
            transform_args = self.dataset_cfg.augment_args.transform_method_args
            model_name = getattr(transform_args, 'model_name', 'CustomMLP')
            model_params = getattr(transform_args, 'model_params', {})

            if not hasattr(models, model_name):
                raise ValueError(f"Model '{model_name}' not found in models.py for rotate_selectively transform.")
            model_cls = getattr(models, model_name)

            self.classifier = model_cls(**model_params).to(self.device)
            classifier_path = transform_args.classifier_path
            loaded = torch.load(classifier_path, map_location='cpu')
            if 'model_state_dict' in loaded:
                state_dict = loaded['model_state_dict']
            elif 'state_dict' in loaded:
                state_dict = loaded['state_dict']
            else:
                raise ValueError(f"Invalid model state dict in checkpoint: {classifier_path}")
            
            self.classifier.load_state_dict(state_dict)
            self.classifier.eval()
            
            # Get rotation selection strategy and threshold from config
            self.rotation_selection_strategy = getattr(transform_args, 'rotation_selection_strategy', 'random_then_check')
            self.probability_threshold = getattr(transform_args, 'probability_threshold', 0.75)
            print(f'Rotation selection strategy: {self.rotation_selection_strategy}')
            
            # Precompute classifier outputs for all rotations of all datapoints
            print("Precomputing classifier outputs for all rotations...")
            self.rotation_probs, self.valid_rotations = self._precompute_rotation_probs()
            print("Precomputation complete.")
        else:
            self.rotation_probs = None
            self.valid_rotations = None
            self.rotation_selection_strategy = None
            self.probability_threshold = None
            
        self.num_rotated = 0
        self.num_transform_calls = 0 
        
    def _precompute_rotation_probs(self):
        """
        Precompute classifier probabilities for all 4 rotations of every datapoint.
        Also precomputes which rotations are valid (pass threshold) for each datapoint.
        Processes in batches for efficiency.
        
        Returns:
            tuple: (rotation_probs_dict, valid_rotations_dict)
                - rotation_probs_dict: Dictionary mapping idx -> dict mapping angle -> probability tensor
                - valid_rotations_dict: Dictionary mapping idx -> list of valid angles
        """
        rotation_probs = {}
        valid_rotations = {}
        batch_size = 256  # Process multiple datapoints in batches
        
        with torch.no_grad():
            dataset_size = len(self.base_dataset)
            
            for batch_start in tqdm(range(0, dataset_size, batch_size), desc="Precomputing rotations"):
                batch_end = min(batch_start + batch_size, dataset_size)
                batch_indices = range(batch_start, batch_end)
                
                # Prepare batch: for each image, create all 4 rotations
                batch_images = []
                for idx in batch_indices:
                    image, _ = self.base_dataset[idx]
                    for angle in self.rotation_angles:
                        rotated_im = transforms.functional.rotate(image, angle)
                        batch_images.append(rotated_im)
                
                # Stack all rotated images into one large batch
                # Shape: (batch_size * 4, C, H, W)
                large_batch = torch.stack(batch_images).to(self.device)
                
                # Get logits for entire batch at once
                logits = self.classifier(large_batch) # batch x 2 I think
                
                # Compute probabilities
                probs = torch.nn.functional.softmax(logits, dim=1) # still batch x 2
                
                # Store probabilities and compute valid rotations for each datapoint
                for i, idx in enumerate(batch_indices):
                    probs_dict = {}
                    valid_angles = []
                    
                    for j, angle in enumerate(self.rotation_angles):
                        # Index into the large batch: i * 4 + j
                        prob_idx = i * len(self.rotation_angles) + j
                        prob_tensor = probs[prob_idx].cpu()
                        probs_dict[angle] = prob_tensor
                        
                        # Always include angle = 0 as a valid rotation
                        if angle == 0:
                            valid_angles.append(angle)
                        else:
                            prob_original_ds = prob_tensor[0]
                            if prob_original_ds > self.probability_threshold:
                                valid_angles.append(angle)
                    
                    rotation_probs[idx] = probs_dict
                    valid_rotations[idx] = valid_angles
        
        # Print how many dataset points have at least N rotations with max prob > 0.75, for N = 1, 2, 3, 4
        rotations_per_datapoint = len(self.rotation_angles) if hasattr(self, "rotation_angles") else 4  # default 4
        counts = [0 for _ in range(rotations_per_datapoint + 1)]  # index i = how many datapoints have >= i high-prob rotations

        for idx in range(len(rotation_probs)):
            cnt = 0
            for angle in self.rotation_angles:
                # max_prob = rotation_probs[idx][angle].max().item()
                # if max_prob < threshold:
                #     cnt += 1
                prob_original_ds = rotation_probs[idx][angle][0]
                if prob_original_ds > self.probability_threshold:
                    cnt += 1
            # For every k in 1..cnt, this idx contributes to "at least k"
            for k in range(1, cnt + 1):
                counts[k] += 1

        for k in range(1, rotations_per_datapoint + 1):
            print(f'Number of datapoints with at least {k} rotation(s) with prob unrotated > {self.probability_threshold}: {counts[k]}')
        return rotation_probs, valid_rotations
    
    def _pre_rotate_classes(self, rotate_classes):
        """
        Pre-rotate all images of specified classes by a random angle (0, 90, 180, or 270 degrees).
        Rotations are deterministic based on the index - same image always gets the same rotation.
        
        Args:
            rotate_classes: List of class labels to rotate (e.g., [3, 4])
        """
        # Create a mapping of indices to rotated images
        self.pre_rotated_data = {}
        
        # Use a seed for deterministic rotation
        seed = getattr(self.dataset_cfg, 'training_seed', 42) if self.dataset_cfg else 42
        np.random.seed(seed)
        torch.manual_seed(seed)

        print(f'Prerotation classes {rotate_classes}')
        
        for idx in tqdm(range(len(self.base_dataset)), desc="Pre-rotating classes"):
            image, label = self.base_dataset[idx]
            
            # Check if this label is in rotate_classes
            if label in rotate_classes:
                # Randomly select rotation angle (0, 90, 180, or 270) deterministically based on index
                # Use index to seed random selection so same image always gets same rotation
                np.random.seed(seed + idx)
                angle = np.random.choice([0, 90, 180, 270])
                rotated_image = transforms.functional.rotate(image, float(angle))
                self.pre_rotated_data[idx] = rotated_image
            # If not in rotate_classes, we'll return the original in __getitem__
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        # If this index was pre-rotated, return the rotated version
        if self.pre_rotated_data is not None and idx in self.pre_rotated_data:
            image = self.pre_rotated_data[idx]
            _, label = self.base_dataset[idx]  # Get original label
            return image, label
        else:
            # Return original data
            return self.base_dataset[idx]
    
    def transform_operator(self, data, idx):
        """
        Apply rotation transform to MNIST data.
        
        Args:
            data: Tuple of (image, label) from MNIST dataset
            idx: Index of the sample (used for deterministic rotation selection if randomized_transform is False)
            
        Returns:
            Tuple of (rotated_image, label)
        """

        
        transform_method_args = getattr(self.dataset_cfg.augment_args, 'transform_method_args', None)
        transform_method = getattr(transform_method_args, 'method', 'rotate')

        # remind self and document -- what is supposed to be passed in and out?? why is it tuple, None???? bc label not extracted yet??

        ##why is this function getting a None input as the second input??
        self.num_transform_calls += 1
        if transform_method == 'rotate':
            self.num_rotated += 1
            return transforms.functional.rotate(data[0], random.choice([0, 90, 180, 270])), data[1]
        elif transform_method == 'rotate_selectively':
            if self.rotation_probs is None or self.valid_rotations is None:
                raise ValueError("rotation_probs not initialized. Ensure classifier is loaded and precomputation completed.")
            
            if self.rotation_selection_strategy == 'random_then_check':
                # Original behavior: pick random rotation, check if it passes threshold
                angle = random.choice(self.rotation_angles)
                probs = self.rotation_probs[idx][angle]
                max_prob = torch.max(probs)
                
                if max_prob < self.probability_threshold:
                    self.num_rotated += 1
                    rotated_im = transforms.functional.rotate(data[0], angle)
                    return rotated_im, data[1]
                else:
                    return data[0], data[1]
                    
            elif self.rotation_selection_strategy == 'try_all_then_sample':
                # Use precomputed valid rotations
                valid_angles = self.valid_rotations[idx]
                
                if len(valid_angles) > 0:
                    # Sample randomly from valid rotations
                    angle = random.choice(valid_angles)
                    self.num_rotated += 1
                    rotated_im = transforms.functional.rotate(data[0], angle)
                    return rotated_im, data[1]
                else:
                    # No valid rotations, return original
                    return data[0], data[1]
            else:
                raise ValueError(f"Unknown rotation_selection_strategy: {self.rotation_selection_strategy}")
        
    
    def label_operator(self, data):
        """
        Extract label from MNIST data tuple.
        
        Args:
            data: Tuple of (image, label) or just data
            
        Returns:
            Tuple of (data, label)
        """
        return data[0], data[1]
        # if isinstance(data, tuple) and len(data) == 2:
        #     return data
        # return data, None


class MNISTDatasetConfig(DatasetConfig):
    """Configuration for MNIST datasets."""
    
    def create_dataset(self, dataset_dir: str, cfg: Any) -> Tuple[Any, Optional[Any], Optional[Any]]:
        base_dataset = MNISTDataset(dataset_dir, dataset_cfg=cfg.dataset, train=True, download=True)
        return base_dataset, None, None
    
    def get_criterion(self, task: str, dataset_cfg: Any, means=None, stds=None) -> nn.Module:
        return nn.CrossEntropyLoss()
    
    def get_aux_criteria(self, task: str, dataset_cfg: Any, means=None, stds=None) -> Dict[str, callable]:
        return {'accuracy': lambda outputs, targets: (outputs.argmax(1) == targets).sum().item() / (targets.size(0))}
    
    def get_split_function(self, dataset_name: str, dataset_cfg: Any) -> str:
        return 'standard'


import os
import h5py
import torch
from torch.utils.data import Dataset
from bisect import bisect_right
from functools import lru_cache
from typing import Optional, Sequence, Union

import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from functools import lru_cache
from typing import Optional, Sequence, Union, Tuple, Dict, Any

class CosmoBenchDataset(BaseDataset):
    """
    Simplified CosmoBench dataset that loads point clouds from HDF5 files.
    Returns plain PyTorch tensors with shape (N, 3) for point coordinates.
    """

    def __init__(self, dataset_dir: str, max_samples: int = 1000):
        """
        Initialize CosmoBench dataset.
        
        Args:
            dataset_dir: Directory containing the HDF5 file
            max_samples: Maximum number of samples to load (for subset)
        """
        Dataset.__init__(self)
        BaseDataset.__init__(self, dataset_cfg=None)
        self.dataset_dir = dataset_dir
        self.max_samples = max_samples
        print('CosmoBenchDataset max_samples: ', self.max_samples)
        
        # Load all data at initialization (simple approach)
        self.data_list = self._load_data()
        
    def _load_data(self):
        """Load all point clouds from HDF5 file."""
        import h5py
        import os
        
        h5_path = os.path.join(self.dataset_dir, "top5000_halos_train.hdf5")
        print(f"Loading CosmoBench data from: {h5_path}")
        
        data_list = []
        
        with h5py.File(h5_path, 'r') as f:
            # Navigate to BSQ group
            bsq_group = f['BSQ']
            
            # Get all subgroup names (BSQ_0, BSQ_1, etc.)
            group_names = [name for name in bsq_group.keys() if name.startswith('BSQ_')]
            group_names = sorted(group_names, key=lambda x: int(x.split('_')[1]))
            
            # Limit to max_samples
            group_names = group_names[:self.max_samples]
            
            for group_name in group_names:
                group = bsq_group[group_name]
                
                # Read X, Y, Z coordinates
                x = torch.from_numpy(group['X'][:]).float()
                y = torch.from_numpy(group['Y'][:]).float() 
                z = torch.from_numpy(group['Z'][:]).float()
                
                # Stack into (N, 3) tensor - just return the points tensor directly
                points = torch.stack([x, y, z], dim=1)
                data_list.append(points)
        
        print(f"Loaded {len(data_list)} point clouds")
        return data_list
    
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        return self.data_list[idx]
    
    def canonicalize_operator(self, data, idx):
        method = getattr(self.dataset_cfg.augment_args, 'canonicalize_method', 'PCA')
        return utils.canonicalize_points(data, method=method)

    def label_operator(self, data):
        if isinstance(data, (list, tuple)) and len(data) == 2:
            return data
        return data, None
    
    def transform_operator(self, data, idx):
        # Check if discrete rotations are enabled
        discrete_rotations = getattr(self.dataset_cfg, 'discrete_rotations', False)
        
        if discrete_rotations:
            # 90-degree rotations and axis flips
            import random
            
            # Generate random 90-degree rotation around each axis
            rotation_angles = [0, 90, 180, 270]  # degrees
            angle_x = random.choice(rotation_angles)
            angle_y = random.choice(rotation_angles)
            angle_z = random.choice(rotation_angles)
            
            # Generate random axis flips (multiply by -1)
            flip_x = random.choice([-1, 1])
            flip_y = random.choice([-1, 1])
            flip_z = random.choice([-1, 1])
            
            # Create rotation matrices
            from scipy.spatial.transform import Rotation as R
            import numpy as np
            
            # Convert to radians
            angle_x_rad = np.radians(angle_x)
            angle_y_rad = np.radians(angle_y)
            angle_z_rad = np.radians(angle_z)
            
            # Create rotation matrices for each axis
            rot_x = R.from_euler('x', angle_x_rad).as_matrix()
            rot_y = R.from_euler('y', angle_y_rad).as_matrix()
            rot_z = R.from_euler('z', angle_z_rad).as_matrix()
            
            # Combine rotations
            combined_rotation = rot_z @ rot_y @ rot_x
            
            # Apply axis flips
            flip_matrix = np.array([[flip_x, 0, 0], [0, flip_y, 0], [0, 0, flip_z]])
            final_rotation = combined_rotation @ flip_matrix
            
            rotation_matrix = torch.tensor(final_rotation, dtype=torch.float32, device=data.device)
            rotated_points = torch.matmul(data, rotation_matrix.T)
            
            return rotated_points
        else:
            # Original full 3D rotation behavior
            fixed_quats = utils.get_fixed_quaternions()
            
            if getattr(self.dataset_cfg, 'randomized_transform', False):
                total = len(fixed_quats)
                id_use = int(torch.randint(total, (1,)))
                quat = fixed_quats[id_use]
            else:
                qlen = len(fixed_quats)
                if idx > qlen:
                    import random
                    idx = random.randint(0, qlen - 1)
                quat = fixed_quats[idx % qlen]
            
            from scipy.spatial.transform import Rotation as R
            rotation = R.from_quat(quat)
            rotation_matrix = torch.tensor(rotation.as_matrix(), dtype=torch.float32, device=data.device)
            rotated_points = torch.matmul(data, rotation_matrix.T)
            
            return rotated_points

class CosmoBenchDatasetConfig(DatasetConfig):
    def create_dataset(self, dataset_dir: str, cfg: Any) -> Tuple[Any, Optional[Any], Optional[Any]]:
        # Use subset size from config if available
        # max_samples = getattr(cfg.dataset.split_args, 'subset_size', 1000)
        base_dataset = CosmoBenchDataset(dataset_dir=dataset_dir, max_samples=cfg.dataset.max_samples)
        return base_dataset, None, None
    
    def get_criterion(self, task: str, dataset_cfg: Any, means=None, stds=None) -> nn.Module:
        if task == 'classification':
            return nn.CrossEntropyLoss()
        else:
            return nn.MSELoss()
    
    def get_aux_criteria(self, task: str, dataset_cfg: Any, means=None, stds=None) -> Dict[str, callable]:
        # Return auxiliary metrics
        return {
            'accuracy': lambda outputs, targets: (outputs.argmax(1) == targets).sum().item() / targets.size(0),
            'MAE': lambda outputs, targets: torch.mean(torch.abs(outputs - targets)).item()
        }
    
    def get_split_function(self, dataset_name: str, dataset_cfg: Any) -> str:
        # Return 'standard' for normal splits, or custom split names
        return 'standard'



# =============================================================================
# DATASET REGISTRY
# =============================================================================
# Maps dataset names to their configuration classes

DATASET_REGISTRY = {
    'qm9': QM9DatasetConfig(),
    'qm9_local': QM9DatasetConfig(),
    'qm9_atomic': QM9DatasetConfig(),
    'modelnet': ModelNetDatasetConfig(),
    'qm7': QM7DatasetConfig(),
    'md17': MD17DatasetConfig(),
    'oc20': OC20DatasetConfig(),
    'toycircle': ToyCircleDatasetConfig(),
    'swissroll': SwissRollDatasetConfig(),
    'MNIST': MNISTDatasetConfig(),
    'cosmobench': CosmoBenchDatasetConfig(),
    'gaussian': GaussianDatasetConfig(),
}


# =============================================================================
# EXAMPLE: HOW TO ADD A NEW DATASET CONFIG
# =============================================================================
"""
To add a new dataset configuration, follow these steps:

1. Create a new class inheriting from DatasetConfig:

class MyNewDatasetConfig(DatasetConfig):
    def create_dataset(self, dataset_dir: str, cfg: Any) -> Tuple[Any, Optional[Any], Optional[Any]]:
        # Create your dataset here
        base_dataset = MyNewDataset(root=dataset_dir, **cfg.dataset.kwargs)
        means, stds = compute_means_stds(base_dataset)  # if needed
        return base_dataset, means, stds
    
    def get_criterion(self, task: str, dataset_cfg: Any, means=None, stds=None) -> nn.Module:
        # Return appropriate loss function
        if task == 'classification':
            return nn.CrossEntropyLoss()
        else:
            return nn.MSELoss()
    
    def get_aux_criteria(self, task: str, dataset_cfg: Any, means=None, stds=None) -> Dict[str, callable]:
        # Return auxiliary metrics
        return {
            'accuracy': lambda outputs, targets: (outputs.argmax(1) == targets).sum().item() / targets.size(0),
            'MAE': lambda outputs, targets: torch.mean(torch.abs(outputs - targets)).item()
        }
    
    def get_split_function(self, dataset_name: str, dataset_cfg: Any) -> str:
        # Return 'standard' for normal splits, or custom split names
        return 'standard'

2. Add your dataset to the registry:

DATASET_REGISTRY['my_new_dataset'] = MyNewDatasetConfig()

3. That's it! The new dataset will automatically work with the simplified get_dataset function.

Example usage in config:
dataset:
  name: "my_new_dataset"
  task: "classification"
  # ... other config options
"""

    
