import torch

import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool, MessagePassing
from torch_geometric.utils import add_self_loops, degree
import numpy as np
from scipy.spatial.transform import Rotation as R
from sklearn.model_selection import train_test_split
import time
import matplotlib.pyplot as plt
import pandas as pd
from torch.optim.lr_scheduler import StepLR
from torch.optim.lr_scheduler import CosineAnnealingLR
import utils 
from models import TransformerModel
from datasets import AugmentedMD17Dataset

if torch.cuda.is_available():
  device = torch.device('cuda')
else:
  device = torch.device('cpu')

import os
#data_dir = os.environ['DATA_DIR'] #'/data/NFS/potato/hanlaw' #
os.environ['CUDA_VISIBLE_DEVICES'] = "3"
os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
import argparse

def getArgumentParser():
    """ Get arguments from command line"""
    parser = argparse.ArgumentParser(description="Script to map two symmetrically different charge/magnetic densities and learn order parameters.")
    parser.add_argument('-dataset',
                        '--dataset',
                        dest = 'dataset',
                        help = 'dataset to run',
                        default = 'revised ethanol'
    )
    return parser

def plot_losses(train_losses, val_losses, early_stopping_epoch):
    epochs = list(range(1, len(train_losses) + 1))
    
    plt.figure(figsize=(8,6))
    plt.plot(epochs, train_losses, label="Train Loss", color='blue')
    plt.plot(epochs, val_losses, label="Validation Loss", color='red')
    
    # Mark early stopping epoch
    if early_stopping_epoch is not None:
        plt.axvline(x=early_stopping_epoch, color='black', linestyle='--', label="Early Stopping Epoch")
    
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training and Validation Loss")
    plt.savefig("losses.pdf")
    
def evaluate_and_plot(model, subset, num_atom_types,subset_indices,figname="test_preds.pdf"):
    model.eval()
    true_energies = []
    pred_energies = []
    dataset = subset.dataset
    # Loop through a subset of the dataset
    for idx in subset_indices:
        data, label,force = dataset[idx]  # label is the normalized energy
        data = data.to(device)
        label = label.to(device)
        # Get model prediction
        with torch.no_grad():
            prediction = utils.apply_fwd_pass(model,data,dataset_type="md17",max_nodes=num_atom_types) # Assuming the model returns energy predictions
        
        # Unnormalize the predictions and labels
        true_energy = dataset.unnormalize(label.detach().cpu())
        pred_energy = dataset.unnormalize(prediction.detach().cpu())
        
        true_energies.append(true_energy.item())
        pred_energies.append(pred_energy.item())
    
    # Plotting the true vs predicted energy values
    plt.figure(figsize=(8, 6))
    plt.scatter(true_energies, pred_energies, label="Predicted vs True", alpha=0.7)
    plt.plot([min(true_energies), max(true_energies)], [min(true_energies), max(true_energies)], 'r--', label="Ideal")
    plt.xlabel('True Energy (eV)')
    plt.ylabel('Predicted Energy (eV)')
    plt.title('Model Predictions vs True Values')
    plt.savefig(figname)

def plot_md17_energy(train_subset, train_indices, val_subset, val_indices):
    dataset_train = train_subset.dataset
    dataset_val = val_subset.dataset
    true_energies_train = []
    true_energies_val = []

    # Collect true energies for training set
    for idx in train_indices:
        data, label,force = dataset_train[idx]  # label is the normalized energy
        data = data.to(device)
        label = label.to(device)
        true_energy = dataset_train.unnormalize(label.detach().cpu())
        true_energies_train.append(true_energy.item())

    # Collect true energies for validation set
    for idx in val_indices:
        data, label,force = dataset_val[idx]  # label is the normalized energy
        data = data.to(device)
        label = label.to(device)
        true_energy = dataset_val.unnormalize(label.detach().cpu())
        true_energies_val.append(true_energy.item())

    # Plot both histograms on the same figure
    plt.hist(true_energies_train, bins=50, alpha=0.5, label="Train Set", edgecolor='black')
    plt.hist(true_energies_val, bins=50, alpha=0.5, label="Validation Set", edgecolor='black')

    # Add titles and labels
    plt.title("Energy Distribution for Train and Validation Sets")
    plt.xlabel("Energy")
    plt.ylabel("Frequency")
    plt.legend()

    # Save the plot
    plt.savefig("hist_energy_combined.pdf")
    plt.close()

def main():
    options = getArgumentParser().parse_args()
    datadir = '/data/NFS/potato/ehofgard/MD17'
    dataset = options.dataset
    molecule = dataset

    # Prepare datasets
    dataset = AugmentedMD17Dataset(
        root=datadir, molecule=molecule,apply_random_rot_frac=0.0)
    test_indices_df = pd.read_csv('configs/dataset/md17_splits/index_test_01.csv', header=None)
    test_indices = test_indices_df[0].tolist()
    train_indices_df = pd.read_csv('configs/dataset/md17_splits/index_train_01.csv', header=None)
    train_indices = train_indices_df[0].tolist()

    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, test_indices[:900])
    test_dataset = torch.utils.data.Subset(dataset,test_indices[900:])

    batch_size = 64 #64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    plot_md17_energy(train_dataset,train_indices,val_dataset,test_indices[:900])

    num_atoms = len(train_dataset[0][0].z)
    num_atom_types = max(train_dataset[0][0].z).item()
    num_node_features = int(num_atom_types + 3)
    max_nodes = int(num_atoms)
    # can overfit w/ 512 and no dropout for aspirin/ethanol
    hidden_dim = 512
    num_heads = 8
    num_layers = 8
    output_dim = 1
    dataset_type = "md17"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerModel(
        num_node_features=num_node_features,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        output_dim=output_dim,
        max_nodes=max_nodes,
        use_pos_embedding = True,
        dropout=0.1
    ).to(device)
    print(f'Model has {sum(p.numel() for p in model.parameters() if p.requires_grad)} parameters')
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)#, weight_decay=1e-5)
    # Update the output dimension for regression
    #scheduler = StepLR(optimizer, step_size=100, gamma=0.05)
    num_epochs = 2001
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    output_dim = 1  # Predicting a scalar energy value
    # Update loss function to Mean Squared Error for regression
    energy_loss = nn.MSELoss()
    force_loss = nn.MSELoss()
    energy_weight = 1
    force_weight = 1
    # Training Loop
    train_losses = []
    val_losses = []
    patience = 1000  # Number of epochs to wait for improvement
    best_val_loss = float('inf')
    best_train_loss = float('inf')
    epochs_without_improvement = 0 # Track the best validation loss
    train = True
    if train:
        for epoch in range(num_epochs):
            running_loss = 0.0
            
            model.train()
            
            for batch in train_loader:
                data, expected, forces = batch
                forces = forces.reshape((len(data.energy) * num_atoms, 3)).to(device)
                data = data.to(device)
                expected = expected.to(device).float().view(-1, 1)  # Ensure expected is a float tensor and reshaped for regression
                
                # Zero the gradients
                optimizer.zero_grad()

                # Forward pass
                data.pos.requires_grad_()  # Ensure gradients are computed for positions
                outputs = utils.apply_fwd_pass(model, data, dataset_type, num_atom_types)
                
                # Compute energy loss
                # Step 2: Compute energy loss
                eloss = energy_loss(outputs, expected)

                # Step 3: Backward pass for energy loss, retain graph for force loss calculation
                eloss.backward(retain_graph=True)  # Retain the graph for further gradient calculations

                # Step 4: Compute predicted forces (negative gradient of energy)
                forces_pred = -data.pos.grad  # Forces are the negative gradient of energy w.r.t. positions

                # Step 5: Compute force loss
                floss = force_loss(forces_pred, forces)

                # Step 6: Total loss (sum of energy and force losses)
                total_loss = energy_weight*eloss + force_weight*floss

                # Step 7: Zero gradients, backward pass for total loss, optimizer step
                optimizer.zero_grad()  # Zero out gradients before backward pass
                total_loss.backward()  # Perform backward on the total loss

                # Step 8: Optimizer step
                optimizer.step()  # Update model parameters
                
                # Track running loss
                running_loss += total_loss.item()
            scheduler.step()    
            # Calculate average loss for the epoch
            epoch_train_loss = running_loss / len(train_loader)
            train_losses.append(epoch_train_loss)
            if epoch_train_loss < best_train_loss:
                best_train_loss = epoch_train_loss
                best_train_model_state_dict = model.state_dict()
                torch.save(best_train_model_state_dict, 'best_model_train.pth')
            # Validation
            val_loss = 0.0
            model.eval()
            #with torch.no_grad():
            for batch in val_loader:
                # Prepare the data
                #forces = forces.reshape((len(data.energy) * num_atoms, 3)).to(device)
                data, expected, forces = batch
                forces = forces.reshape((len(data.energy) * num_atoms, 3)).to(device)
                data = data.to(device)
                expected = expected.to(device).float().view(-1, 1)

                data.pos.requires_grad_()  # Enable gradient computation for positions
                
                # Forward pass: Compute model outputs (e.g., energy)
                outputs = utils.apply_fwd_pass(model, data, dataset_type, num_atom_types)

                # Compute energy loss
                eloss = energy_loss(outputs, expected)
                with torch.enable_grad():
                    grad_outputs = torch.ones_like(outputs)
                    forces_pred = -torch.autograd.grad(outputs, data.pos, grad_outputs=grad_outputs, create_graph=False)[0]
                # Compute forces using the model (negative gradient of energy)
                #forces_pred = -data.pos.grad  # Negative gradient for forces
                #floss = force_loss(forces_pred, forces)  # Force loss

                # Combine energy and force losses
                total_loss = energy_weight*eloss + force_weight*floss
                
                # Accumulate the validation loss
                val_loss += total_loss.item()
                    
            # Calculate average validation loss
            epoch_val_loss = val_loss / len(val_loader)
            val_losses.append(epoch_val_loss)
            
            # Early stopping logic
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                best_model_state_dict = model.state_dict()
                torch.save(best_model_state_dict, 'best_model.pth')
                epochs_without_improvement = 0  # Reset counter if validation loss improves
            else:
                epochs_without_improvement += 1

            # If validation loss hasn't improved for 'patience' epochs, stop training
            if epochs_without_improvement >= patience:
                print(f'Early stopping at epoch {epoch + 1} with best validation loss: {best_val_loss:.4f}')
                break
            
            # Print progress
            if epoch % 10 == 0:
                print(f"Epoch {epoch + 1}, Train Loss: {epoch_train_loss:.4f}")
                print(f"Validation Loss: {epoch_val_loss:.4f}")

        # Save the best validation loss
        #with open('all_best_losses_new_model.txt', 'a') as f:
        #    f.write(f"{molecule}:\n")
        #    f.write(f"Best Validation Loss: {best_val_loss:.4f}\n")
        #    f.write("\n")

        print(f"Best Validation Loss: {best_val_loss:.4f}")
        print(f"Best Train Loss: {best_train_loss:.4f}")
        # Plot loss
        plot_losses(train_losses, val_losses, epoch + 1)

    model.load_state_dict(torch.load('best_model_train.pth'))
    model.eval()  # Set the model to evaluation mode

    # Test evaluation using MSE
    
    test_loss = 0.0
    with torch.no_grad():
        for data, labels,force in test_loader:  # Assuming test_loader contains your test data
            data = data.to(device)
            labels = labels.to(device)
            predictions = utils.apply_fwd_pass(model, data, dataset_type, num_atom_types)
            loss = energy_loss(predictions, labels)  # MSE loss
            test_loss += loss.item()  # Accumulate the test loss

    # Calculate the mean test loss (MSE)
    mean_test_loss = test_loss / len(test_loader)
    print(f'Test MSE Loss: {mean_test_loss}')
    
    evaluate_and_plot(model,test_dataset,num_atom_types=num_atom_types,subset_indices=test_indices[:900])

    model.load_state_dict(torch.load('best_model_train.pth'))
    model.eval()  # Set the model to evaluation mode
    evaluate_and_plot(model,train_dataset,num_atom_types=num_atom_types,subset_indices=train_indices,figname="train_preds.pdf")

if __name__ == '__main__':
    main()
