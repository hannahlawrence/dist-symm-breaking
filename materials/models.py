import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import math
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool, MessagePassing
from torch_geometric.utils import add_self_loops, degree
import numpy as np
from scipy.spatial.transform import Rotation as R
from sklearn.model_selection import train_test_split
import time
from utils import generate_random_quaternion, rotate_molecule, canonicalize_molecule
from torch_geometric.utils import scatter
import utils
from torch_geometric.utils import to_dense_batch

class MoleculeNet(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.conv1 = GCNConv(11, hidden_dim)  # Input features = 11 (QM9 default)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 4)  # Output = 4 (quaternion)

    def forward(self, data):
        # are the positions being used here???? hang on


        x, edge_index, batch = data.x, data.edge_index, data.batch
        #print('input shape', x.shape)
        x = self.conv1(x, edge_index).relu()
        x = self.conv2(x, edge_index).relu()
        x = global_mean_pool(x, batch)  # Pooling over the graph
        x = self.fc1(x).relu()
        x = self.fc2(x)  # Quaternion prediction

        #print('prediction shape', x.shape)
        return x

# Step 1: Custom GNN layer with position-awareness
class PositionAwareConv(MessagePassing):
    def __init__(self, in_channels, out_channels):
        super().__init__(aggr='add')  # Add aggregation
        self.lin = nn.Linear(in_channels + 1, out_channels)  # Node features + distance
        self.mlp = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels)
        )

    def forward(self, x, edge_index, pos):
        # Add self-loops to the adjacency matrix
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))

        # Compute edge attributes (relative distances)
        row, col = edge_index
        edge_attr = torch.norm(pos[row] - pos[col], dim=-1).unsqueeze(-1)  # Relative distances

        # Propagate messages
        return self.propagate(edge_index, x=x, edge_attr=edge_attr, pos=pos)

    def message(self, x_j, edge_attr):
        # Combine node features and edge attributes
        return self.lin(torch.cat([x_j, edge_attr], dim=-1))

    def update(self, aggr_out):
        # Pass aggregated messages through an MLP
        return self.mlp(aggr_out)

# Step 2: Full MoleculeNet model
class MoleculeNetWithPositions(nn.Module):
    def __init__(self, input_dim=11, hidden_dim=64, num_classes=-1):
        super().__init__()
        self.conv1 = PositionAwareConv(input_dim, hidden_dim)  # 11 = QM9 atom features
        self.conv2 = PositionAwareConv(hidden_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.as_classification_problem = (num_classes > 0)
        if num_classes < 0:
          self.fc2 = nn.Linear(hidden_dim, 4)  # Output quaternion (x, y, z, w)
        else:
          self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, data):
        x, edge_index, pos, batch = data.x, data.edge_index, data.pos, data.batch


        #print('x', x.device)
        # Apply position-aware convolutions
        x = self.conv1(x, edge_index, pos).relu()
        x = self.conv2(x, edge_index, pos).relu()

        # Pool to get graph-level representation
        # x = global_mean_pool(x, batch) # INVARIANT VERSION

        # Step 2: Aggregate node features to a graph-level feature
        #print('x before scatter', x.shape)
        x = scatter(x, data.batch, dim=0, reduce='mean')
        #print('batch', data.batch.shape, torch.min(data.batch), torch.max(data.batch))
        #print('x after scatter', x.shape)

        # Fully connected layers
        x = self.fc1(x).relu()
        x = self.fc2(x)  # Predict quaternion
        if not self.as_classification_problem:
          x = utils.normalize_quaternions(x)
        return x


# Step 1: Define a custom Message Passing Layer with Rotation Equivariance
class EquivariantMessagePassing(MessagePassing):
    def __init__(self, input_dim, hidden_dim):
        super().__init__(aggr='add')  # Aggregate messages with summation
        self.fc_edge = nn.Linear(input_dim, hidden_dim)
        self.fc_node = nn.Linear(hidden_dim, hidden_dim)
        self.fc_vector = nn.Linear(1, hidden_dim)  # Learn from distances

    def forward(self, x, edge_index, edge_attr):
        """
        x: Node features [num_nodes, input_dim]
        edge_index: Graph connectivity [2, num_edges]
        edge_attr: Edge attributes (e.g., distances) [num_edges, 1]
        """
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        """
        x_i: Central node features [num_edges, hidden_dim]
        x_j: Neighbor node features [num_edges, hidden_dim]
        edge_attr: Edge attributes (e.g., distances) [num_edges, 1]
        """
        # Compute messages with equivariant dependence on edge_attr (e.g., distance)
        edge_embedding = self.fc_edge(edge_attr)
        message = x_j + edge_embedding  # Combine features equivariantly
        return message

    def update(self, aggr_out, x):
        """
        aggr_out: Aggregated messages [num_nodes, hidden_dim]
        x: Original node features [num_nodes, input_dim]
        """
        return self.fc_node(aggr_out) + x  # Residual connection for stability

# Step 2: Define the Model
class EquivariantMPNN(nn.Module):
    def __init__(self, hidden_dim, output_dim):
        super().__init__()

        input_dim = 4 #11
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # Message passing layers
        self.mp1 = EquivariantMessagePassing(input_dim, hidden_dim)
        self.mp2 = EquivariantMessagePassing(hidden_dim, hidden_dim)

        # Generic MLP applied to equivariant features
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        # Step 1: Message Passing
        x = self.mp1(x, edge_index, edge_attr)
        x = self.mp2(x, edge_index, edge_attr)

        # Step 2: Aggregate node features to a graph-level feature
        graph_feature = scatter(x, data.batch, dim=0, reduce='mean')

        # Step 3: Pass through MLP for classification
        out = self.mlp(graph_feature)
        return out


# non-rotation-equivariant transformer (so just permutations)
# Transformer Model
'''
class TransformerModel(nn.Module):
    def __init__(self, num_node_features, hidden_dim, num_heads, num_layers, output_dim, max_nodes=29,use_pos_embedding = True):
        super().__init__()
        self.max_nodes = max_nodes
        self.use_pos_embedding = use_pos_embedding
        # Embedding layers for nodes
        self.node_embedding = nn.Linear(num_node_features, hidden_dim)
        if self.use_pos_embedding:
            self.positional_encoding = nn.Parameter(torch.zeros(max_nodes, hidden_dim))

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=num_heads, 
            dim_feedforward=hidden_dim * 4,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Pooling layer
        self.pooling = nn.Linear(hidden_dim, hidden_dim)

        # Final regression layer
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, mask=None):
        """
        x: [batch_size, max_nodes, num_node_features]
        mask: [batch_size, max_nodes], binary mask for padding
        """

        # Embed nodes
        if self.use_pos_embedding:
            x = self.node_embedding(x) + self.positional_encoding[:x.size(1)]
        else:
            x = self.node_embedding(x)

        # Apply transformer
        out = self.transformer(x, src_key_padding_mask=~mask if mask is not None else None)

        # Pooling (mean over all nodes in the molecule)
        pooled = torch.sum(out * mask.unsqueeze(-1), dim=1) / mask.sum(dim=1, keepdim=True)

        # Output prediction
        return self.output_layer(pooled)
'''
class TransformerModel(nn.Module):
    def __init__(self, num_node_features, hidden_dim, num_heads, num_layers, output_dim, max_nodes=29,
                 use_pos_embedding=True, dropout=0.1, weight_decay=1e-5, normalize_energy=True):
        super().__init__()
        self.max_nodes = max_nodes
        self.use_pos_embedding = use_pos_embedding
        self.normalize_energy = normalize_energy  # Flag to toggle normalization
        
        # Embedding layers for nodes
        self.node_embedding = nn.Linear(num_node_features, hidden_dim)
        
        # Positional encoding (optional)
        if self.use_pos_embedding:
            self.positional_encoding = nn.Parameter(torch.zeros(max_nodes, hidden_dim))

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=num_heads, 
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Layer normalization for better stability
        self.layer_norm = nn.LayerNorm(hidden_dim)

        # Pooling layer to summarize graph-level representation
        self.pooling = nn.Linear(hidden_dim, hidden_dim)

        # Output layer for energy prediction
        self.energy_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)  # energy output (scalar)
        )
        
        # Normalization parameters (to be computed during training)
        self.energy_mean = None
        self.energy_std = None

        # Weight decay regularization (L2)
        self.weight_decay = weight_decay

    def normalize_energy_fn(self, energy):
        if self.energy_mean is not None and self.energy_std is not None:
            # Normalize energy
            return (energy - self.energy_mean) / self.energy_std
        return energy

    def denormalize_energy_fn(self, energy):
        if self.energy_mean is not None and self.energy_std is not None:
            # Denormalize energy
            return energy * self.energy_std + self.energy_mean
        return energy

    def forward(self, x, mask=None):
        """
        x: [batch_size, max_nodes, num_node_features]
        mask: [batch_size, max_nodes], binary mask for padding
        """
        
        # Embed nodes
        if self.use_pos_embedding:
            x = self.node_embedding(x) + self.positional_encoding[:x.size(1)]
        else:
            x = self.node_embedding(x)

        # Apply transformer
        out = self.transformer(x, src_key_padding_mask=~mask if mask is not None else None)

        # Pooling (mean over all nodes in the molecule)
        pooled = torch.sum(out * mask.unsqueeze(-1), dim=1) / mask.sum(dim=1, keepdim=True)

        # Apply layer normalization after pooling
        pooled = self.layer_norm(pooled)

        # Predict energy (scalar value)
        energy = self.energy_layer(pooled)

        if self.normalize_energy:
            # Normalize energy
            energy = self.normalize_energy_fn(energy)

        return energy

    def get_optimizer(self, lr=1e-4):
        # Optimizer with weight decay
        return torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=self.weight_decay)

    def compute_forces(self, x, energy):
        # Compute forces (negative gradient of energy with respect to positions)
        x.requires_grad_()  # Ensure x has a gradient
        
        # Compute energy loss and gradients
        energy_loss = energy.sum()  # Example: sum energy for simplicity
        energy_loss.backward()

        # Forces are the negative gradient of the energy w.r.t. the positions
        forces = -x.grad

        if self.normalize_energy:
            # Denormalize forces by multiplying by the energy std
            forces = forces * self.energy_std

        return forces, energy_loss

    def update_energy_statistics(self, energy):
        """
        Update normalization parameters (mean and std) based on the energy values seen in the dataset.
        """
        self.energy_mean = energy.mean()
        self.energy_std = energy.std()

'''
class TransformerModel(nn.Module):
    def __init__(self, num_node_features, hidden_dim, num_heads, num_layers, output_dim, max_nodes=29,
                 use_pos_embedding=True, dropout=0.1, weight_decay=1e-5):
        super().__init__()
        self.max_nodes = max_nodes
        self.use_pos_embedding = use_pos_embedding
        
        # Embedding layer for nodes
        self.node_embedding = nn.Linear(num_node_features, hidden_dim)
        
        # Positional encoding (sinusoidal)
        if self.use_pos_embedding:
            self.positional_encoding = self.sinusoidal_encoding(max_nodes, hidden_dim)
        
        # Transformer encoder with pre-layer normalization
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, 
            nhead=num_heads, 
            dim_feedforward=hidden_dim * 8,  # Increased feedforward size
            dropout=dropout,
            activation=F.silu,  # Swish activation
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # Self-attention pooling
        self.attention_pooling = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Output layer
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )
        
        # Weight decay regularization
        self.weight_decay = weight_decay
    
    def sinusoidal_encoding(self, max_len, hidden_dim):
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, hidden_dim, 2).float() * (-math.log(10000.0) / hidden_dim))
        pos_encoding = torch.zeros(max_len, hidden_dim)
        pos_encoding[:, 0::2] = torch.sin(position * div_term)
        pos_encoding[:, 1::2] = torch.cos(position * div_term)
        return nn.Parameter(pos_encoding, requires_grad=False)
    
    def forward(self, x, mask=None):
        """
        x: [batch_size, max_nodes, num_node_features]
        mask: [batch_size, max_nodes], binary mask for padding
        """
        # Embed nodes
        x = self.node_embedding(x)
        if self.use_pos_embedding:
            x = x + self.positional_encoding[:x.size(1)]
        
        # Apply layer norm before transformer
        x = self.layer_norm(x)
        
        # Apply transformer
        out = self.transformer(x, src_key_padding_mask=~mask if mask is not None else None)
        
        # Self-attention pooling
        attn_weights = torch.softmax(self.attention_pooling(out), dim=1)
        pooled = torch.sum(out * attn_weights, dim=1)
        
        # Output prediction
        return self.output_layer(pooled)
    
    def get_optimizer(self, lr=1e-4):
        return torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=self.weight_decay)
'''
