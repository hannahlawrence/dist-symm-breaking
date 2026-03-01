"""
CLI entry point for running experiments using the dsb package.

Usage:
    cd scripts
    python main.py --config-name=config

Or with overrides:
    python main.py --config-name=mnist_classification ++training.epochs=10
"""
from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib.pyplot as plt
import numpy as np
import pickle
import time
import copy
import warnings

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch_geometric.datasets import QM9, MD17, ModelNet
import torch_geometric
from torch_geometric.data import Batch
from torch_geometric.nn import GCNConv, global_mean_pool, MessagePassing
from torch_geometric.utils import add_self_loops, degree, to_dense_batch
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from sklearn.model_selection import train_test_split
import time
from torch.utils.data import Subset
from pathlib import Path
import torch_geometric.transforms as T

# Import from the dsb package
from dsb import utils
from dsb import models
from dsb.datasets import (
    MetaPairDetectionDataset,
    MetaDetectionDataset,
    MetaAugmentedDataset,
    ModelNetDataset,
    EfficientLocalQM9,
    ToyCircleDataset,
    SwissRollDataset,
    AugmentedModelNetDataset,
    QM7TensorDataset,
    CosmoBenchDataset,
    DATASET_REGISTRY
)
from dsb.train import train_model

import hydra
import omegaconf
from omegaconf import DictConfig, OmegaConf
import random
import os
import wandb
from datetime import datetime
import pandas as pd
from argparse import Namespace
import torchvision
from torchvision import transforms

def set_seed(seed=42):
    # PyTorch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    random.seed(seed)

    np.random.seed(seed)

    # CuDNN for deterministic behavior (optional)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False

# Handle CUDA profiler with proper error handling
try:
    from ctypes import cdll
    libcudart = cdll.LoadLibrary('libcudart.so')
    CUDA_PROFILER_AVAILABLE = True
except OSError as e:
    warnings.warn(f"CUDA profiler not available: {e}. Profiling disabled.")
    libcudart = None
    CUDA_PROFILER_AVAILABLE = False

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

# Handle DATA_DIR with clear error message
data_dir = os.environ.get('DATA_DIR')
if data_dir is None:
    raise EnvironmentError(
        "DATA_DIR environment variable not set. "
        "Please set it to your data directory: export DATA_DIR=/path/to/data"
    )

def get_transform_operator(dataset_cfg, return_g=False):
    """
    Returns a transformation operator function based on the dataset configuration.
    """
    fixed_quaternions = utils.get_fixed_quaternions()
    dset_name = dataset_cfg.name
    if dset_name == 'md17' or dset_name == 'oc20':
        if "randomized_transform" in dataset_cfg and dataset_cfg.randomized_transform:
            transform_operator = (lambda data, idx: utils.randomized_rotation(data, idx, fixed_quaternions, return_g=return_g))
        else:
            transform_operator = (lambda data, idx: utils.memoized_rotation(data, idx, fixed_quaternions))
    return transform_operator

def get_label_operator(dataset_cfg, base_dataset, transform_operator=None):
    """
    Returns a labeling operator function based on the dataset configuration and base dataset.
    """
    dset_name = dataset_cfg.name

    if dataset_cfg.task == 'detect_transform':
        return None

    # Check if base_dataset class has a label_operator method
    base_cls = base_dataset.__class__
    if hasattr(base_cls, 'label_operator') and callable(getattr(base_cls, 'label_operator')):
        print(f"Using dataset class {base_cls.__name__} label_operator method")
        return (lambda data: base_cls.label_operator(data, dataset_cfg, base_dataset, transform_operator))

    # Fallback to task-specific logic
    print(f"Base class {base_cls.__name__} does not have label_operator defined, using fallback function")

    if dataset_cfg.task == 'predict_g':
        transform_return_g_operator = get_transform_operator(dataset_cfg, return_g=True)
        label_operator = (lambda data: utils.get_label_g_from_gx(data, transform_return_g_operator))
        return label_operator

    if dset_name == 'md17':
        means, stds = utils.get_md17_means_stds(base_dataset)
        label_operator = (lambda data: utils.get_label_from_md17_element(data, means, stds))
    elif dset_name == 'oc20':
        label_operator = (lambda data, idx: utils.get_label_from_oc20_element(data, idx))
    elif 'MNIST' in dset_name:
        label_operator = (lambda data: (data[0], data[1]))
    else:
        label_operator = (lambda data: (data, None))

    return label_operator

def get_canonicalize_operator(dataset_cfg):
    """
    Returns a canonicalization operator function based on the dataset configuration.
    """
    dset_name = dataset_cfg.name
    if dset_name == 'md17':
        canonicalize_operator = None
    elif dset_name == 'oc20':
        canonicalize_operator = None
    else:
        canonicalize_operator = None
    return canonicalize_operator

def get_dataset(cfg, dataset_dir):
    """
    Simplified dataset creation using the dataset registry pattern.
    """
    from dsb.datasets import DATASET_REGISTRY, BaseDataset, QM9Base

    dataset_cfg = cfg.dataset
    dset_name = dataset_cfg.name
    dset_task = dataset_cfg.task
    detection_args = dataset_cfg.detection_args
    augment_args = dataset_cfg.augment_args

    dataset_config = DATASET_REGISTRY.get(dset_name)
    if not dataset_config:
        raise ValueError(f"Unknown dataset: {dset_name}. Available datasets: {list(DATASET_REGISTRY.keys())}")

    base_dataset, means, stds = dataset_config.create_dataset(dataset_dir, cfg)
    print('length of base dataset: ', len(base_dataset))

    if isinstance(base_dataset, BaseDataset):
        base_dataset.dataset_cfg = dataset_cfg
        base_dataset.name = dataset_cfg.name

    dataset_config.print_dataset_stats(means, stds, dataset_cfg)

    base_cls = type(base_dataset)

    if hasattr(base_dataset, 'transform_operator') and callable(getattr(base_dataset, 'transform_operator')):
        transform_operator = base_dataset.transform_operator
    else:
        print(f"Base dataset {base_cls.__name__} does not have transform_operator defined, using fallback function")
        transform_operator = get_transform_operator(dataset_cfg)

    if dataset_cfg.task == 'detect_transform':
        label_operator = None
    else:
        label_operator = dataset_config.get_label_operator(base_dataset, dataset_cfg.task, transform_operator)

    if hasattr(base_dataset, 'canonicalize_operator') and callable(getattr(base_dataset, 'canonicalize_operator')):
        canonicalize_operator = base_dataset.canonicalize_operator
    else:
        print(f"Base dataset {base_cls.__name__} does not have canonicalize_operator defined, using fallback function")
        canonicalize_operator = get_canonicalize_operator(dataset_cfg)

    split_function = dataset_config.get_split_function(dset_name, dataset_cfg)

    if split_function == 'anderson':
        absolute_train_indices, absolute_val_indices, absolute_test_indices = get_train_test_val_qm9_anderson_splits(dataset_dir, len(base_dataset), random_state=cfg.training.split_seed)
    else:
        full_train_indices, absolute_test_indices = get_train_test_inds(len(base_dataset), dataset_cfg, random_state=cfg.training.split_seed)
        absolute_train_indices, absolute_val_indices = get_validation_inds(len(full_train_indices), full_train_indices=full_train_indices, dataset_cfg=dataset_cfg, random_state=cfg.training.split_seed)

    absolute_inds = {'train': absolute_train_indices, 'val': absolute_val_indices, 'test': absolute_test_indices}

    if augment_args.do_augment:
        transform_list = []
        transform_first = getattr(augment_args, 'transform_first', False)

        canonicalize_index = None
        transform_index = None

        if augment_args.canonicalize > 0:
            canonicalize_index = len(transform_list)
            transform_list.append((canonicalize_operator, augment_args.canonicalize))

        if augment_args.transform > 0:
            transform_index = len(transform_list)
            transform_list.append((transform_operator, augment_args.transform))

        if transform_first and len(transform_list) == 2:
            transform_list.reverse()
            canonicalize_index, transform_index = transform_index, canonicalize_index

        processed_dataset = MetaAugmentedDataset(base_dataset, transform_list, label_operator=label_operator)

        for split in ['train', 'val', 'test']:
            if not getattr(augment_args, split):
                print(f"Turning off {split} augmentation (except canonicalization)")
                exclude = []
                if getattr(augment_args, 'canonicalize_all', False) and canonicalize_index is not None:
                    exclude = [canonicalize_index]
                    print(" (except canonicalization)")
                else:
                    print()

                processed_dataset.turn_off_transforms(
                    absolute_inds[split],
                    exclude_indices=exclude
                )
    else:
        processed_dataset = MetaAugmentedDataset(base_dataset, transform_list=[], label_operator=label_operator)

    if dataset_cfg.task == 'detect_transform':
        transformed_class_balance = detection_args.transformed_class_balance
        dataset = MetaDetectionDataset(processed_dataset, transform_operator, transformed_class_balance=transformed_class_balance)
    elif dataset_cfg.task == 'task_dependent':
        task_dependent_args = dataset_cfg.task_dependent_args
        if task_dependent_args.binary_detection:
            dataset = MetaPairDetectionDataset(processed_dataset, mismatched_pair_balance=task_dependent_args.mismatched_pair_balance)
        else:
            dataset = processed_dataset
    else:
        dataset = processed_dataset

    if dset_task == 'detect_transform' or (dset_task == 'task_dependent' and (dataset_cfg.task_dependent_args.binary_detection or ('modelnet' in dset_name))):
        criterion = nn.CrossEntropyLoss()
        aux_criteria = {'accuracy': utils.classification_loss}
        if dset_task == 'task_dependent' and ('modelnet' in dset_name):
            aux_criteria = dataset_config.get_aux_criteria(dset_task, dataset_cfg, means, stds)
    else:
        criterion = dataset_config.get_criterion(dset_task, dataset_cfg, means, stds)
        aux_criteria = dataset_config.get_aux_criteria(dset_task, dataset_cfg, means, stds)

    return dataset, criterion, aux_criteria, absolute_inds, label_operator

def check_splits(train_indices, val_indices, test_indices, verbose=True):
    if verbose:
        num = 10
        print('First few train', train_indices[0:num])
        print('First few val', val_indices[0:num])
        print('First few test', test_indices[0:num])

    train_set = set(train_indices)
    val_set = set(val_indices)
    test_set = set(test_indices)
    train_val_overlap = train_set & val_set
    train_test_overlap = train_set & test_set
    val_test_overlap = val_set & test_set

    if train_val_overlap or train_test_overlap or val_test_overlap:
        print("Overlap detected between splits!")
        if train_val_overlap:
            print(f"Overlap between train and val: {train_val_overlap}")
        if train_test_overlap:
            print(f"Overlap between train and test: {train_test_overlap}")
        if val_test_overlap:
            print(f"Overlap between val and test: {val_test_overlap}")
        return False

    total_length = len(train_indices) + len(val_indices) + len(test_indices)
    print(f'Length of train split: {len(train_indices)}')
    print(f'Length of val split: {len(val_indices)}')
    print(f'Length of test split: {len(test_indices)}')
    print(f'Total length: {total_length}')

    print("Splits are valid: No overlaps and correct total size.")
    return True

def get_train_test_inds(dataset_len, dataset_cfg, random_state=0):
    if dataset_cfg.split_args.use_full_dataset:
        train_indices, test_indices = train_test_split(range(dataset_len), test_size=dataset_cfg.split_args.test_prop, random_state=random_state)
    else:
        if "use_predefined_splits" in dataset_cfg.split_args and dataset_cfg.split_args.use_predefined_splits:
            test_indices_df = pd.read_csv(hydra.utils.to_absolute_path(dataset_cfg.split_args.test_indices), header=None)
            test_indices = test_indices_df[0].tolist()
            train_indices_df = pd.read_csv(hydra.utils.to_absolute_path(dataset_cfg.split_args.train_indices), header=None)
            train_indices = train_indices_df[0].tolist()
        else:
            random.seed(random_state)
            indices = random.sample(range(dataset_len), dataset_cfg.split_args.subset_size)
            train_indices, test_indices = train_test_split(indices, test_size=dataset_cfg.split_args.test_prop, random_state=random_state)

    return train_indices, test_indices

def get_validation_inds(train_size, full_train_indices, dataset_cfg, random_state=0):
    train_indices, val_indices = train_test_split(range(train_size), test_size=dataset_cfg.split_args.validation_args.val_prop, random_state=random_state)

    absolute_train_indices = [full_train_indices[i] for i in train_indices]
    absolute_val_indices = [full_train_indices[i] for i in val_indices]

    return absolute_train_indices, absolute_val_indices

def get_train_test_val_qm9_anderson_splits(dataset_dir, dataset_len, random_state=0):
    included_idxs, excluded_idxs = utils.remove_uncharacterized_molecules(dataset_dir)

    Nmols = len(included_idxs)
    Ntrain = 100000
    Ntest = int(0.1 * Nmols)
    Nval = Nmols - (Ntrain + Ntest)

    np.random.seed(random_state)
    data_permutation = np.random.permutation(Nmols)

    train_indices, val_indices, test_indices, extra_indices = np.split(
        data_permutation, [Ntrain, Ntrain + Nval, Ntrain + Nval + Ntest]
    )

    assert len(extra_indices) == 0, (
        f"Split was inexact {len(train_indices)} {len(val_indices)} {len(test_indices)} with {len(extra_indices)} extra."
    )

    train_indices = included_idxs[train_indices]
    val_indices = included_idxs[val_indices]
    test_indices = included_idxs[test_indices]

    return train_indices, val_indices, test_indices

def get_datasets_from_inds(absolute_inds, dataset):
    train_set = torch.utils.data.Subset(dataset, absolute_inds['train'])
    val_set = torch.utils.data.Subset(dataset, absolute_inds['val'])
    test_set = torch.utils.data.Subset(dataset, absolute_inds['test'])
    return train_set, val_set, test_set

def compute_class_prior_baseline(base_dataset, split_inds):
    """Compute majority-class and class-prior baselines from raw labels (no model needed).

    Returns a dict with:
      - class_counts: {label: count} for each split
      - majority_class_accuracy: accuracy of always predicting the most common class
      - class_prior_accuracy: expected accuracy of a predictor that samples from the class prior
    """
    results = {}
    for split, inds in split_inds.items():
        labels = [int(base_dataset.data[i].y.item()) for i in inds]
        counts = {}
        for lbl in labels:
            counts[lbl] = counts.get(lbl, 0) + 1
        n = len(labels)
        majority_acc = max(counts.values()) / n
        class_prior_acc = sum((c / n) ** 2 for c in counts.values())
        results[split] = {
            'class_counts': counts,
            'majority_class_accuracy': majority_acc,
            'class_prior_accuracy': class_prior_acc,
        }
        print(f'[{split}] Trivial baseline — majority class: {majority_acc:.4f}, '
              f'class prior: {class_prior_acc:.4f}')
    return results

def get_loaders(datasets, batch_size, num_workers, dataset_type):
    if 'qm9' in dataset_type or dataset_type == 'md17' or dataset_type == 'oc20' or 'qm7' in dataset_type or dataset_type == 'modelnet':
        dataloader_class = torch_geometric.loader.DataLoader
    else:
        dataloader_class = torch.utils.data.DataLoader
    dataloaders = {}
    for ky, dset in datasets.items():
        if ky == 'train':
            shuffle = True
            drop_last = True  # Drop incomplete batches for consistent batch size during training
        else:
            shuffle = False
            drop_last = False
        dataloaders[ky] = dataloader_class(
            dset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),  # Speed up CPU->GPU transfer
            persistent_workers=num_workers > 0,  # Keep workers alive between epochs
            drop_last=drop_last
        )
    return dataloaders

def get_model(model_cfg):
    model_class = getattr(models, model_cfg.name)
    model = model_class(**model_cfg.model_args)

    if "E3" in model_cfg.name:
        model = torch.compile(model,fullgraph=True,dynamic=True)

    return model.to(device)

def get_canon_model(cfg):
    model = get_model(cfg.dataset.task_dependent_args.c_args)
    if cfg.dataset.task_dependent_args.c_args.init_nz:
        model.apply(utils.init_weights)
    return model


def create_scheduler(optimizer, cfg):
    """
    Create a learning rate scheduler based on config.

    Supported schedulers:
    - none: No scheduler
    - cosine: CosineAnnealingLR with optional warmup
    - step: StepLR
    - plateau: ReduceLROnPlateau
    """
    scheduler_cfg = getattr(cfg.training, 'scheduler', None)
    if scheduler_cfg is None or scheduler_cfg.get('name', 'none') == 'none':
        return None

    name = scheduler_cfg.name
    num_epochs = cfg.training.epochs

    if name == 'cosine':
        warmup_epochs = scheduler_cfg.get('warmup_epochs', 0)
        min_lr = scheduler_cfg.get('min_lr', 0)

        if warmup_epochs > 0:
            # Use sequential scheduler with warmup
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
            )
            main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=num_epochs - warmup_epochs, eta_min=min_lr
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[warmup_epochs]
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=num_epochs, eta_min=min_lr
            )

    elif name == 'step':
        step_size = scheduler_cfg.get('step_size', 10)
        gamma = scheduler_cfg.get('gamma', 0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    elif name == 'plateau':
        factor = scheduler_cfg.get('factor', 0.1)
        patience = scheduler_cfg.get('patience', 10)
        min_lr = scheduler_cfg.get('min_lr', 0)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=factor, patience=patience, min_lr=min_lr
        )

    else:
        print(f"Unknown scheduler: {name}, using no scheduler")
        return None

    return scheduler


def get_distance_func(cfg, separate_by_label=True):
    from dsb.baselines import chamfer_kernel, compute_mmd, hausdorff_kernel, stupid_kernel

    pval_method = cfg.pvalue.method
    if 'mmd' in pval_method:
        if 'chamfer' in pval_method:
            individual_distance_function = chamfer_kernel
        elif 'hausdorff' in pval_method:
            individual_distance_function = hausdorff_kernel
        elif 'stupid' in pval_method:
            individual_distance_function = stupid_kernel
        def dist_func(batch0, batch1):
            list0 = batch0[0].to_data_list()
            list1 = batch1[0].to_data_list()

            all_data = list0 + list1
            all_labels = torch.cat((batch0[1], batch1[1]))

            total_len = len(list0) + len(list1)

            if separate_by_label:
                compare0inds = torch.where(all_labels == 0)[0]
                compare1inds = torch.where(all_labels == 1)[0]
                ln = min(int(torch.sum(compare0inds)), int(torch.sum(compare1inds)))
            else:
                randperm = random.sample(range(total_len), total_len)
                compare0inds = randperm[0:(total_len // 2)]
                compare1inds = randperm[(total_len // 2):]

            compare0inds = torch.tensor(compare0inds)
            compare1inds = torch.tensor(compare1inds)

            compare0 = [all_data[i] for i in compare0inds]
            compare1 = [all_data[i] for i in compare1inds]

            print('compare0', len(compare0), 'compare1', len(compare1))

            batch0, batch1 = Batch.from_data_list(compare0), Batch.from_data_list(compare1)

            if cfg.dataset.name == 'qm9' or cfg.dataset.name == 'oc20':
                pos0, mask0 = utils.preprocess(batch0, dataset_type="qm9_mmd")
                pos1, mask1 = utils.preprocess(batch1, dataset_type="qm9_mmd")
                assert len(pos0.shape) <= 3, f"Unexpected pos0 shape: {pos0.shape}"
                total = compute_mmd(pos0, pos1, mask0, mask1, kernel_func=individual_distance_function)
            else:
                pos0 = torch.stack([all_data[i].pos for i in compare0inds])
                pos1 = torch.stack([all_data[i].pos for i in compare1inds])
                mask0 = None
                mask1 = None
                total = compute_mmd(pos0, pos1, kernel_func=individual_distance_function)
            return total

    return dist_func

def compute_p_value(datasets, cfg, save_dir, criterion, aux_criteria):
    pval_args = cfg.pvalue
    pval_method = cfg.pvalue.method

    if pval_method != 'classifier':
        distance_func_for_calibration = get_distance_func(cfg, separate_by_label=False)
        distance_func_for_actual = get_distance_func(cfg, separate_by_label=True)

    train_dataset_size = len(datasets['train'])
    test_dataset_size = len(datasets['test'])

    datasets['train'].dataset.set_rotate_everything(True)
    datasets['val'].dataset.set_rotate_everything(True)
    datasets['test'].dataset.set_rotate_everything(True)
    calibration_dists = []
    calibration_sample_size = pval_args.calibration_args.sample_size
    train_sample_size = int(pval_args.calibration_args.train_ratio * calibration_sample_size)
    test_sample_size = calibration_sample_size - train_sample_size
    for sample_ind in range(pval_args.calibration_args.num_samples):

        train_inds = random.sample(range(train_dataset_size), train_sample_size)
        test_inds = random.sample(range(test_dataset_size), test_sample_size)

        train_set_for_calib = Subset(datasets['train'], train_inds)
        test_set_for_calib = Subset(datasets['test'], test_inds)

        start = time.time()
        if pval_method == 'classifier':
            dataloaders = get_loaders({'train': train_set_for_calib, 'test': test_set_for_calib}, batch_size=cfg.training.batch_size, num_workers=cfg.training.num_workers, dataset_type = cfg.dataset.name)

            results, results_file = basic_model_functionality(dataloaders=dataloaders, cfg=cfg, save_dir=os.path.join(save_dir, f'calibration_dist_{sample_ind}'), criterion=criterion, aux_criteria=aux_criteria)

            dist = results['train_results']['best_test_accuracy']
        else:
            dataloaders = get_loaders({'train': train_set_for_calib, 'test': test_set_for_calib}, batch_size=cfg.pvalue.calibration_args.sample_size, num_workers=cfg.training.num_workers, dataset_type = cfg.dataset.name)

            baseline_dists = []
            for train_batch, test_batch in zip(dataloaders['train'], dataloaders['test']):

                batch_dist = distance_func_for_calibration(train_batch, test_batch)
                baseline_dists.append(batch_dist)
            dist = torch.mean(torch.tensor(baseline_dists))
        end = time.time()
        print(f'Run {sample_ind} of calibration had distance {dist} and took {(end - start)/60.0} min')

        calibration_dists.append(float(dist))

    datasets['train'].dataset.set_rotate_everything(False)
    datasets['val'].dataset.set_rotate_everything(False)
    datasets['test'].dataset.set_rotate_everything(False)

    orig_start = time.time()
    actual_dists = []
    sample_size = pval_args.distance_args.sample_size
    train_sample_size = int(pval_args.distance_args.train_ratio * sample_size)
    test_sample_size = sample_size - train_sample_size
    print(f'train_sample_size {train_sample_size} test_sample_size {test_sample_size}')
    print(f'train_dataset_size {train_dataset_size} test_dataset_size {test_dataset_size}')
    for sample_ind in range(pval_args.distance_args.num_samples):

        train_inds = random.sample(range(train_dataset_size), train_sample_size)
        test_inds = random.sample(range(test_dataset_size), test_sample_size)

        train_set_for_calib = Subset(datasets['train'], train_inds)
        test_set_for_calib = Subset(datasets['test'], test_inds)

        start = time.time()
        if pval_method == 'classifier':

            dataloaders = get_loaders({'train': train_set_for_calib, 'test': test_set_for_calib}, batch_size=cfg.training.batch_size, num_workers=cfg.training.num_workers, dataset_type = cfg.dataset.name)

            results, results_file = basic_model_functionality(dataloaders=dataloaders, cfg=cfg, save_dir=os.path.join(save_dir, f'actual_dist_{sample_ind}'), criterion=criterion, aux_criteria=aux_criteria)

            dist = results['train_results']['best_test_accuracy']
        else:
            dataloaders = get_loaders({'train': train_set_for_calib, 'test': test_set_for_calib}, batch_size=cfg.pvalue.distance_args.sample_size, num_workers=cfg.training.num_workers, dataset_type = cfg.dataset.name)

            baseline_dists = []
            for train_batch, test_batch in zip(dataloaders['train'], dataloaders['test']):

                batch_dist = distance_func_for_actual(train_batch, test_batch)
                baseline_dists.append(batch_dist)

            dist = torch.mean(torch.tensor(baseline_dists))
        end = time.time()
        print(f'Run {sample_ind} of actual had distance {dist} and took {(end - start)/60.0} min')

        actual_dists.append(float(dist))
    end = time.time()
    print(f'Computing the actual distances took {(end-orig_start)/60.0} min')

    avg_actual_dist = torch.mean(torch.tensor(actual_dists))
    diffs = (avg_actual_dist - torch.tensor(calibration_dists))
    dist_is_smaller = torch.where(diffs < 0)[0]
    p_value = (1 + len(dist_is_smaller)) / (1 + len(calibration_dists))

    return float(p_value), actual_dists, calibration_dists

def basic_model_functionality(dataloaders, cfg, save_dir, criterion=None, aux_criteria=None):

    checkpoint_dir = os.path.join(data_dir, os.path.join('checkpoints', save_dir))
    os.makedirs(checkpoint_dir, exist_ok=True)

    os.makedirs(save_dir, exist_ok=True)
    print(f'Saving at {save_dir}')

    if cfg.training.use_wandb:
        primitive_cfg = omegaconf.OmegaConf.to_container(
            cfg, resolve=True, throw_on_missing=True
        )
        wandb_mode = getattr(cfg.training, 'wandb_mode', 'online')
        wandb.init(project='dist-symm-breaking',
        name=save_dir,
        tags=[cfg.dataset.name, cfg.dataset.task],
        group=cfg.dataset.name,
        config=primitive_cfg,
        mode=wandb_mode)

    if cfg.dataset.name == 'toycircle':
        train_viz_function = utils.plot_decision_boundary
    else:
        train_viz_function = None

    add_canon_params = False
    canon_model = None
    num_canon_param = 0
    if cfg.dataset.task == 'task_dependent':
        c_args = cfg.dataset.task_dependent_args.c_args
        if c_args.learned:
            add_canon_params = True
        canon_model = get_canon_model(cfg)
        num_canon_param = utils.count_parameters(canon_model)
        print(f'Number of parameters in canon_model: {num_canon_param}')

    if 'add_to_input_features' in cfg.model and cfg.model.add_to_input_features:
        cfg.model.model_args.input_features += cfg.model.add_to_input_features

    model = get_model(cfg.model)

    num_param = utils.count_parameters(model)
    print(f'Number of parameters in model: {num_param}')
    print(f'Model device: {next(model.parameters()).device}')

    if cfg.training.use_wandb:
        wandb.log({
            "model/num_parameters": num_param,
            "model/num_parameters_millions": num_param / 1e6,
            "model/model_name": cfg.model.name
        })
        if canon_model is not None:
            wandb.log({
                "model/num_canon_parameters": num_canon_param,
                "model/num_canon_parameters_millions": num_canon_param / 1e6,
                "model/total_parameters": num_param + num_canon_param,
                "model/total_parameters_millions": (num_param + num_canon_param) / 1e6,
                "model/canon_model_name": cfg.dataset.task_dependent_args.c_args.name
            })

    if add_canon_params:
        optimizer = optim.Adam(list(model.parameters()) + list(canon_model.parameters()), lr=cfg.training.learning_rate)
    else:
        optimizer = optim.Adam(model.parameters(), lr=cfg.training.learning_rate)

    # Create learning rate scheduler
    scheduler = create_scheduler(optimizer, cfg)
    if scheduler is not None:
        print(f'Using scheduler: {cfg.training.scheduler.name}')

    if 'load_checkpoint_path' in cfg.training.keys():
        if cfg.training['load_checkpoint_path'] != 'None':
            print(f'Loading from checkpoint {cfg.training.load_checkpoint_path}')
            checkpoint = torch.load(cfg.training.load_checkpoint_path)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            # Load scheduler state if available
            if scheduler is not None and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict'] is not None:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            # Load canon_model state if available
            if canon_model is not None and 'canon_model_state_dict' in checkpoint and checkpoint['canon_model_state_dict'] is not None:
                canon_model.load_state_dict(checkpoint['canon_model_state_dict'])

    # Get early stopping config
    early_stopping_cfg = getattr(cfg.training, 'early_stopping', None)
    if early_stopping_cfg is not None and early_stopping_cfg.get('enabled', False):
        early_stopping_patience = early_stopping_cfg.get('patience', 10)
        early_stopping_min_delta = early_stopping_cfg.get('min_delta', 0.0)
        print(f'Early stopping enabled with patience={early_stopping_patience}, min_delta={early_stopping_min_delta}')
    else:
        early_stopping_patience = None
        early_stopping_min_delta = 0.0

    # Get gradient clipping config
    grad_clip_norm = getattr(cfg.training, 'grad_clip_norm', None)
    if grad_clip_norm is not None:
        print(f'Gradient clipping enabled with max_norm={grad_clip_norm}')

    # Get validation frequency config
    val_every_n_epochs = getattr(cfg.training, 'val_every_n_epochs', 1)

    # Get max_batches config (useful for quick testing)
    max_batches = getattr(cfg.training, 'max_batches', None)
    if max_batches is not None:
        print(f'Limiting training to {max_batches} batches per epoch')

    print(f'Using device: {device}')
    train_results = train_model(
        model=model,
        dataloaders=dataloaders,
        criterion=criterion,
        optimizer=optimizer,
        aux_criteria=aux_criteria,
        num_epochs=cfg.training.epochs,
        device=device,
        print_every=cfg.training.print_every,
        verbose=cfg.training.verbose,
        use_wandb=cfg.training.use_wandb,
        dataset_cfg=cfg.dataset,
        save_dir=checkpoint_dir,
        train_viz_function=train_viz_function,
        canon_model=canon_model,
        scheduler=scheduler,
        early_stopping_patience=early_stopping_patience,
        early_stopping_min_delta=early_stopping_min_delta,
        grad_clip_norm=grad_clip_norm,
        val_every_n_epochs=val_every_n_epochs,
        max_batches=max_batches
    )

    src = Path(train_results['checkpoint_path'])
    dst = Path(os.path.join(save_dir, 'model.pt'))

    if dst.exists() or dst.is_symlink():
        dst.unlink()

    dst.symlink_to(src)

    results = {'train_results': train_results, 'config': cfg}
    results['num_param'] = num_param
    results['num_canon_param'] = num_canon_param

    results_file = os.path.join(save_dir, 'results.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump(results, f)

    utils.plot_results(train_results, aux_criteria=aux_criteria, save_prefix=os.path.join(save_dir, 'plot'))

    if cfg.training.use_wandb:
        wandb.finish()

    return results, results_file

def get_name(cfg):
    if 'save_dir' in cfg:
        save_dir = f'{cfg.save_dir}'
    else:
        if 'canonicalize_method' in cfg.dataset.augment_args.keys():
            canon_str = f'_{cfg.dataset.augment_args.canonicalize_method}'
        else:
            canon_str = ""
        save_dir = f'{cfg.dataset.name}-setting_{cfg.dataset.task}-full_ds_{cfg.dataset.split_args.use_full_dataset}-subset_{cfg.dataset.split_args.subset_size}-augment_{cfg.dataset.augment_args.do_augment}_transform_{cfg.dataset.augment_args.transform}-canon_{cfg.dataset.augment_args.canonicalize}{canon_str}-epochs_{cfg.training.epochs}-model_{cfg.model.name}'

    return save_dir

@hydra.main(config_path="../src/dsb/configs", config_name="config", version_base=None)
def main(cfg):
    print("Configuration:\n", OmegaConf.to_yaml(cfg))

    set_seed(cfg.training.training_seed)

    # Start profiler if available
    if CUDA_PROFILER_AVAILABLE:
        libcudart.cudaProfilerStart()

    save_dir = get_name(cfg)

    if os.path.exists(save_dir):
        save_dir = f'{save_dir}_{utils.get_timestamp_for_filename()}'
    save_dir = os.path.join('results', save_dir)

    if data_dir not in cfg.dataset:
        dataset_dir = os.path.join(data_dir, cfg.dataset.directory_name)
    os.makedirs(dataset_dir, exist_ok=True)
    dataset, criterion, aux_criteria, absolute_inds, label_operator = get_dataset(cfg, dataset_dir=dataset_dir)

    print(f'Checking splits', check_splits(absolute_inds['train'], absolute_inds['val'], absolute_inds['test']))

    if cfg.dataset.name == 'modelnet' and hasattr(dataset, 'base_dataset') and hasattr(dataset.base_dataset, 'data'):
        compute_class_prior_baseline(dataset.base_dataset, absolute_inds)

    train_set, val_set, test_set = get_datasets_from_inds(absolute_inds, dataset)

    datasets = {'train': train_set, 'val': val_set, 'test': test_set}

    compute_pvalue = cfg.pvalue.compute_pvalue

    if compute_pvalue:
        p_value, actual_dists, calibration_dists = compute_p_value(datasets, cfg, save_dir=save_dir, criterion=criterion, aux_criteria=aux_criteria)

        print(f'p-value: {p_value}')
        print('     actual dists', actual_dists)
        print('     calibration dists', calibration_dists)

        p_value_res = {'p_value': p_value, 'actual_dists': actual_dists, 'calibration_dists': calibration_dists}

        os.makedirs(save_dir, exist_ok=True)
        filename = os.path.join(save_dir, 'pvalue.pkl')
        with open(filename, 'wb') as f:
            pickle.dump(p_value_res, f)

    else:
        num_workers = cfg.training.num_workers
        if getattr(cfg.training, 'max_batches', None) is not None:
            num_workers = min(num_workers, 2)

        dataloaders = get_loaders(datasets, batch_size=cfg.training.batch_size, num_workers=num_workers, dataset_type = cfg.dataset.name)

        print('Have loaded dataloaders')

        basic_model_functionality(dataloaders, cfg, save_dir, criterion=criterion, aux_criteria=aux_criteria)

    # Stop profiler if available
    if CUDA_PROFILER_AVAILABLE:
        libcudart.cudaProfilerStop()

if __name__ == "__main__":
    main()
