from torch.utils.data import DataLoader, TensorDataset, random_split
import matplotlib.pyplot as plt
import numpy as np
import pickle
import time
import copy

import torch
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
from utils import new_empty_dict
from datasets import RotatedQM9Dataset, DetectRotatedQM9Dataset, AugmentedQM9Dataset

# Set random seed for reproducibility
# torch.manual_seed(42)

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')
    
def train_model(model, dataloaders, criterion, optimizer, aux_criteria={'accuracy': utils.classification_loss}, num_epochs=50, device=torch.device('cpu'), print_every=20, verbose=True):
    # criterion is loss for backprop
    # aux_criteria are a dictionary of auxiliary loss functions to track between outputs and expected, but no backprop related to them. will compute average over batches. key = loss name, value = a criterion (ie takes in two arguments)

    start_time = time.time()
    train_losses, val_losses = [], []
    train_aux_criteria, val_aux_criteria = new_empty_dict(aux_criteria, value=[]), new_empty_dict(aux_criteria, value=[]), # dictionaries of empty lists
    num_aux_criteria = len(aux_criteria.keys())

    num_train_batch = len(dataloaders['train'])
    for epoch in range(num_epochs):

        running_loss = 0.0
        running_aux_criteria = new_empty_dict(aux_criteria, value=0) 
        model.train()
        for batch in dataloaders['train']:
            data, expected = batch
            data, expected = data.to(device), expected.to(device)
            optimizer.zero_grad()

            outputs = utils.apply_fwd_pass(model, data)
            loss = criterion(outputs, expected) 

            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            with torch.no_grad():
                for ac_name, aux_criterion in aux_criteria.items(): # compute auxiliary metrics for this batch, add to running total
                    aux_loss_value = aux_criterion(outputs, expected)
                    running_aux_criteria[ac_name] += aux_loss_value

        # Evaluate model
        epoch_val_loss, epoch_val_criteria = evaluate_model(model=model, val_loader=dataloaders['val'], criterion=criterion, aux_criteria=aux_criteria, device=device, verbose=verbose)

        # Convert to epoch-level metrics
        epoch_train_loss = running_loss / num_train_batch
        train_losses.append(epoch_train_loss)

        for ac_name, _ in aux_criteria.items():
            epoch_aux_loss = running_aux_criteria[ac_name] / num_train_batch
            train_aux_criteria[ac_name].append(epoch_aux_loss)
            val_aux_criteria[ac_name].append(epoch_val_criteria[ac_name])

        val_losses.append(epoch_val_loss)

        if verbose and epoch % print_every == 0:
            print(f"Epoch {epoch + 1}, Train Loss: {epoch_train_loss:.2f}", end="")
            for i, (ac_name, _) in enumerate(aux_criteria.items()):
                print(f" Train {ac_name}: {train_aux_criteria[ac_name][-1]:.2f}", end="")
            print(f"\nValidation Loss: {epoch_val_loss:.2f}", end="")
            for i, (ac_name, _) in enumerate(aux_criteria.items()):
                print(f" Validation {ac_name}: {val_aux_criteria[ac_name][-1]:.2f}", end="")
            current_time = time.time()
            elapsed_time = (current_time - start_time)/60.0
            print(f'\n Elapsed: {elapsed_time:.2f} min')
    return train_losses, val_losses, train_aux_criteria, val_aux_criteria

def evaluate_model(model, val_loader, criterion, aux_criteria, device=torch.device('cpu'), verbose=True):
    # validation
    model.eval()
    
    val_loss = 0.0
    num_aux_criteria = len(aux_criteria.keys())
    epoch_val_criteria = new_empty_dict(aux_criteria, value=0) #np.zeros(num_aux_criteria)
    num_val_batch = len(val_loader)
    with torch.no_grad():
        for batch in val_loader:
            data, expected = batch
            data, expected = data.to(device), expected.to(device)
            outputs = utils.apply_fwd_pass(model, data)

            for ac_name, aux_criterion in aux_criteria.items():
                epoch_val_criteria[ac_name] += aux_criterion(outputs, expected)

            val_loss += criterion(outputs, expected) #.mean().item() # not sure why .mean().item() was here?

        epoch_val_loss = val_loss / num_val_batch

        for ac_name, _ in aux_criteria.items():
            epoch_val_criteria[ac_name] /= num_val_batch

        return epoch_val_loss, epoch_val_criteria
        