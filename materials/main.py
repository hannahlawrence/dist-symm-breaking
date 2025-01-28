from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib.pyplot as plt
import numpy as np
import pickle
import time
import copy

import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool, MessagePassing
from torch_geometric.utils import add_self_loops, degree, to_dense_batch
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from sklearn.model_selection import train_test_split
import time

import utils 
import models
from models import MoleculeNetWithPositions, EquivariantMPNN, TransformerModel, CustomMLP
from datasets import RotatedQM9Dataset, DetectRotatedQM9Dataset, AugmentedQM9Dataset

from train import train_model
import hydra
from omegaconf import DictConfig, OmegaConf

def get_datasets(dataset_cfg):

    return train_set, val_set, test_set

def get_model(model_cfg):

    model_class = getattr(models, model_cfg.name)
    model = model_class(**model_cfg.model_args)
    return model

@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg):
    # Print the loaded configuration
    print('type(cfg)', type(cfg))
    print("Configuration:\n", OmegaConf.to_yaml(cfg))

    # get datasets
    print('dataset config', OmegaConf.to_yaml(cfg.dataset))

    dataloaders = {'train': train_loader, 'val': val_loader, 'test': test_loader}

    # get loss functions based on datasets?
    # criterion, aux_criteria = 

    # get model
    model = get_model(cfg.model)

    # get optimizer
    optimizer = optim.Adam(model.parameters(), lr=cfg.training.learning_rate)

    # call training loop
    train_losses, val_losses, train_aux_criteria, val_aux_criteria = train_model(model=model, 
    dataloaders=dataloaders, 
    criterion=criterion, 
    optimizer=optimizer, 
    aux_criteria=aux_criteria, 
    num_epochs=50, 
    device=torch.device('cpu'), 
    print_every=20, 
    verbose=True)

    # plotting: save based on save_name?? 

    # Access specific values
#     print(f"Dataset: {cfg.dataset.name}, Path: {cfg.dataset.path}")
#     print(f"Model: {cfg.model.name}, Pretrained: {cfg.model.pretrained}")
#     print(f"Training: {cfg.training.epochs} epochs, LR: {cfg.training.learning_rate}")

#     # Example: Training a model using the loaded configuration
#     train_model(cfg)

# def train_model(cfg):
#     print(f"Training {cfg.model.name} on {cfg.dataset.name} for {cfg.training.epochs} epochs...")


if __name__ == "__main__":
    main()