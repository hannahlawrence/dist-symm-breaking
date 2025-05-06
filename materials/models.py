import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GCNConv, global_mean_pool, MessagePassing, BatchNorm
from torch_geometric.utils import add_self_loops, degree
import numpy as np
from scipy.spatial.transform import Rotation as R
from sklearn.model_selection import train_test_split
import time
from utils import generate_random_quaternion, rotate_molecule, canonicalize_molecule, preprocess_data_for_MLP, preprocess
from torch_geometric.utils import scatter
import utils
from torch_geometric.utils import to_dense_batch
from typing import Dict,Union
import e3nn
from e3nn import o3
import e3tools
import e3tools.nn

# using torch.compile
e3nn.set_optimization_defaults(jit_script_fx=False)
torch.set_float32_matmul_precision("high")

class MoleculeNet(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.conv1 = GCNConv(11, hidden_dim)  # Input features = 11 (QM9 default)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 4)  # Output = 4 (quaternion)

    def forward(self, data, **kwargs):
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

    def forward(self, x, edge_index, pos, **kwargs):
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

    def forward(self, data, **kwargs):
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

class MoleculeGNN(nn.Module):
    def __init__(self, input_dim, edge_dim, hidden_dim, num_classes, num_layers, dropout, 
                 norm="batch", use_residual=True, use_layer_norm=True, use_edge_updates=True, 
                 activation="relu"):
        super(MoleculeGNN, self).__init__()
        
        self.num_layers = num_layers
        self.use_residual = use_residual
        self.use_layer_norm = use_layer_norm
        self.use_edge_updates = use_edge_updates

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        # Input layer
        self.convs.append(GATConv(input_dim, hidden_dim))
        if self.use_layer_norm:
            self.norms.append(nn.LayerNorm(hidden_dim))

        # Hidden layers
        for _ in range(num_layers - 1):
            self.convs.append(GATConv(hidden_dim, hidden_dim))
            if self.use_layer_norm:
                self.norms.append(nn.LayerNorm(hidden_dim))

        # Output layer
        self.fc = nn.Linear(hidden_dim, num_classes)

        # Dropout layer
        self.dropout = dropout
        
        # Edge updates
        self.edge_fc = nn.Linear(edge_dim, hidden_dim) if use_edge_updates else None

        # Activation function
        self.activation = getattr(F, activation) if activation in dir(F) else F.relu
        
    def forward(self, data, **kwargs): #x, edge_index, edge_attr, batch, **kwargs):

        data.x = torch.cat([data.x,data.pos], dim=1)
        x = data.x 
        edge_index = data.edge_index 
        edge_attr = data.edge_attr
        batch = data.batch 

        residual = x.clone() if self.use_residual else None
        for i in range(self.num_layers):
            # Edge updates if enabled
            if self.use_edge_updates:
                edge_attr = self.edge_fc(edge_attr)
            # Apply GCNConv layer
            x = self.convs[i](x, edge_index,edge_attr)#, edge_attr)
            x = self.activation(x)
            
            # Optional normalization
            if self.use_layer_norm:
                x = self.norms[i](x)
                
            # Residual connection
            if self.use_residual:
                x = x + residual
                residual = x.clone()

            # Dropout
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Graph-level pooling (global mean pool)
        x = global_mean_pool(x, batch)

        # Output layer (classification/regression)
        x = self.fc(x)
        return x



# Step 1: Define a custom Message Passing Layer with Rotation Equivariance
class EquivariantMessagePassing(MessagePassing):
    def __init__(self, input_dim, hidden_dim):
        super().__init__(aggr='add')  # Aggregate messages with summation
        self.fc_edge = nn.Linear(input_dim, hidden_dim)
        self.fc_node = nn.Linear(hidden_dim, hidden_dim)
        self.fc_vector = nn.Linear(1, hidden_dim)  # Learn from distances

    def forward(self, x, edge_index, edge_attr, **kwargs):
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

    def forward(self, data, **kwargs):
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

class TransformerModel(nn.Module):
    def __init__(self, num_node_features, hidden_dim, num_heads, num_layers, output_dim, num_inputs_without_pos = 1, max_nodes=29,use_all_encoding =False):
        super().__init__()
        self.max_nodes = max_nodes
        self.use_all_encoding = use_all_encoding
        self.num_inputs_without_pos = num_inputs_without_pos
        # Embedding layers for nodes
        # Categorical
        self.node_embedding = nn.Embedding(num_node_features, hidden_dim) # this is the number of atom types + other categorical data
        # For atomic positions
        self.pos_embedding = nn.Linear(3, hidden_dim)

        # additional encoding, not really sure what this is doing atm
        if self.use_all_encoding:
            self.all_encoding = nn.Parameter(torch.zeros(max_nodes, hidden_dim))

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

    def forward(self, data, **kwargs): #x, mask=None, **kwargs):
        """
        x: [batch_size, max_nodes, num_node_features]
        mask: [batch_size, max_nodes], binary mask for padding
        """

        x, mask = preprocess(data, dataset_type=kwargs['dataset_type'], max_nodes=29, filter_mol=kwargs['filter_mol'])

        # Embed nodes
        # Note this currently assumes only atom types are passed in
        categorical_feats = x[:,:,0].long()
        pos_feats = x[:,:,self.num_inputs_without_pos:] 
        if self.use_all_encoding:
            x = self.node_embedding(categorical_feats) + self.pos_embedding(pos_feats) + self.all_encoding[:x.size(1)]
        else:
            x = self.node_embedding(categorical_feats) + self.pos_embedding(pos_feats)

        # Apply transformer
        out = self.transformer(x, src_key_padding_mask=~mask if mask is not None else None)

        # Pooling (mean over all nodes in the molecule)
        pooled = torch.sum(out * mask.unsqueeze(-1), dim=1) / mask.sum(dim=1, keepdim=True)

        # Output prediction
        return self.output_layer(pooled)

class TransformerForMD17Rotation(torch.nn.Module):
    def __init__(self, num_node_features, hidden_dim, num_heads, num_layers, output_dim, max_nodes):
        super(TransformerForMD17Rotation, self).__init__()
        self.embedding = torch.nn.Linear(num_node_features, hidden_dim)  # Embedding the node features (positions)
        self.transformer_layers = torch.nn.ModuleList([
            torch.nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads) for _ in range(num_layers)
        ])
        self.fc_out = torch.nn.Linear(hidden_dim, output_dim)  # Output layer for classification (rotation or not)
        self.max_nodes = max_nodes

    def forward(self, node_features, **kwargs):
        # Data contains 'pos' (positions of atoms)
        
        #x = data.pos  # Shape: [num_nodes, 3] (3D positions of atoms)
        x = self.embedding(node_features)  # Embed the positions into a hidden space
        
        # Reshape for Transformer: (max_nodes, batch_size, hidden_dim)
        x = x.view(self.max_nodes, -1, x.size(-1)) 
        
        # Pass through transformer layers
        for layer in self.transformer_layers:
            x = layer(x)
        
        x = x.mean(dim=0)  # Aggregate over nodes (atoms)

        # Final output layer with sigmoid to produce probability (between 0 and 1)
        output = self.fc_out(x)
        return torch.sigmoid(output)  # Sigmoid to ensure output is between 0 and 1

# Define a small neural network
class SimpleNN(nn.Module):
    def __init__(self, hidden_dim=4):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(2, hidden_dim)  # 2 input features -> 4 hidden neurons
        self.fc2 = nn.Linear(hidden_dim, 2)  # 4 hidden neurons -> 2 output classes

    def forward(self, x, **kwargs):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)  # No softmax; handled by CrossEntropyLoss
        return x

class CustomMLP(nn.Module):
    def __init__(self, input_features, output_features, hidden_features, num_layers, dropout=0.1):
        """
        Initializes a customizable MLP.
        
        Args:
            input_features (int): Number of input features.
            output_features (int): Number of output features.
            hidden_features (int): Number of hidden features in each layer.
            num_layers (int): Number of hidden layers.
            dropout (float): Dropout rate (default: 0.1).
        """
        super().__init__()
        
        # Create a list to hold the layers
        layers = []
        
        # Input layer
        layers.append(nn.Linear(input_features, hidden_features))
        layers.append(nn.LayerNorm(hidden_features))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        
        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_features, hidden_features))
            layers.append(nn.LayerNorm(hidden_features))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        
        # Output layer
        layers.append(nn.Linear(hidden_features, output_features))
        
        # Combine layers into a sequential block
        self.mlp = nn.Sequential(*layers)

    def forward(self, x, **kwargs):
        if type(x) != torch.Tensor:
            print('x', type(x))
            temp = preprocess_data_for_MLP(x)
        else:
            temp = x
        return self.mlp(temp.view(temp.shape[0], -1))

import torch.nn.functional as F

def safe_gram_schmidt_to_rotation_matrix(vectors, eps=1e-6):
    """
    Converts a batch of 6D vectors to 3x3 rotation matrices using Gram-Schmidt,
    with fallback for degenerate or linearly dependent cases.

    Args:
        vectors: Tensor of shape (B, 6)
        eps: Small threshold to detect degenerate vectors

    Returns:
        Tensor of shape (B, 3, 3)
    """
    B = vectors.shape[0]
    assert vectors.shape[1] == 6, "Input must be of shape (B, 6)"
    v1 = vectors[:, 0:3]
    v2 = vectors[:, 3:6]

    # Step 1: Normalize v1 to get b1
    v1_norm = v1.norm(dim=1, keepdim=True).clamp(min=eps)
    b1 = v1 / v1_norm

    # Step 2: Orthogonalize v2 w.r.t. b1 to get b2
    proj = (v2 * b1).sum(dim=1, keepdim=True) * b1
    u2 = v2 - proj
    u2_norm = u2.norm(dim=1, keepdim=True)

    # Identify degenerate cases where u2 is near-zero
    # degenerate_mask = (u2_norm < eps).squeeze(1)  # shape (B,)
    
    # # Default fallback: pick a vector orthogonal to b1 (deterministic)
    # # Use [1,0,0] unless b1 is close to [1,0,0], then use [0,1,0]
    # fallback = torch.tensor([1.0, 0.0, 0.0], device=vectors.device, dtype=vectors.dtype).expand(B, 3)
    # alt_fallback = torch.tensor([0.0, 1.0, 0.0], device=vectors.device, dtype=vectors.dtype).expand(B, 3)

    # dot_with_fallback = (b1 * fallback).sum(dim=1, keepdim=True)
    # fallback = torch.where(dot_with_fallback.abs() > 0.99, alt_fallback, fallback)

    # fallback_u2 = fallback - (fallback * b1).sum(dim=1, keepdim=True) * b1
    # fallback_b2 = F.normalize(fallback_u2, dim=1)

    # Use fallback where degenerate
    b2 = F.normalize(u2, dim=1)
    # b2[degenerate_mask] = fallback_b2[degenerate_mask]

    # Step 3: b3 = b1 × b2 (ensures right-handedness)
    b3 = torch.cross(b1, b2, dim=1)

    # Stack into rotation matrix
    R = torch.stack([b1, b2, b3], dim=2)  # shape (B, 3, 3)
    return R

### Equivariant models, based on https://github.com/prescient-design/e3tools/tree/main/examples/models ###

class E3ConvNet(nn.Module):
    """A simple E(3)-equivariant convolutional neural network, similar to NequIP."""

    def __init__(
        self,
        irreps_out: Union[str, e3nn.o3.Irreps],
        irreps_hidden: Union[str, e3nn.o3.Irreps],
        irreps_sh: Union[str, e3nn.o3.Irreps],
        num_layers: int,
        edge_attr_dim: int,
        atom_type_embedding_dim: int,
        num_atom_types: int,
        max_radius: float,
        **kwargs
    ):
        super().__init__()

        self.irreps_out = o3.Irreps(irreps_out)
        self.irreps_hidden = o3.Irreps(irreps_hidden)
        self.irreps_sh = o3.Irreps(irreps_sh)
        self.num_layers = num_layers
        self.edge_attr_dim = edge_attr_dim
        self.max_radius = max_radius
        self.for_canon = kwargs.get('for_canon', False)

        self.sh = o3.SphericalHarmonics(
            irreps_out=self.irreps_sh, normalize=True, normalization="component"
        )
        self.radial_edge_attr_dim = self.edge_attr_dim
        #self.bonded_edge_attr_dim, self.radial_edge_attr_dim = (
        #    self.edge_attr_dim // 2,
        #    (self.edge_attr_dim + 1) // 2,
        #)
        #self.embed_bondedness = nn.Embedding(2, self.bonded_edge_attr_dim)

        self.atom_embedder = nn.Embedding(
            num_embeddings=num_atom_types,
            embedding_dim=atom_type_embedding_dim,
        )
        self.initial_linear = o3.Linear(
            f"{atom_type_embedding_dim}x0e", self.irreps_hidden
        )

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                e3tools.nn.ConvBlock(
                    irreps_in=self.irreps_hidden,
                    irreps_out=self.irreps_hidden,
                    irreps_sh=self.irreps_sh,
                    edge_attr_dim=self.edge_attr_dim,
                )
            )
        self.output_head = e3tools.nn.EquivariantMLP(
            irreps_in=self.irreps_hidden,
            irreps_out=self.irreps_out,
            irreps_hidden_list=[self.irreps_hidden],
        )

    @torch._dynamo.disable
    def process_input(data):
        data.edge_index = e3tools.radius_graph(data.pos,5.0,data.batch)
        return data

    def forward(
        self,
        data: Dict[str, torch.Tensor],
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Forward pass of the E3Conv model."""

        #data = self.process_input(data)

        # Extract edge attributes.
        pos = data["pos"]
        edge_index = data["edge_index"]

        # don't use bond_mask for now for simplicity
        #bond_mask = data["bond_mask"]

        src, dst = edge_index
        edge_vec = pos[src] - pos[dst]
        edge_sh = self.sh(edge_vec)

        # Compute edge attributes.
        #bonded_edge_attr = self.embed_bondedness(bond_mask)
        radial_edge_attr = e3nn.math.soft_one_hot_linspace(
            edge_vec.norm(dim=1),
            0.0,
            self.max_radius,
            self.radial_edge_attr_dim,
            basis="gaussian",
            cutoff=True,
        )
        edge_attr = radial_edge_attr #torch.cat((bonded_edge_attr, radial_edge_attr), dim=-1)

        # Compute node attributes.
        node_attr = self.atom_embedder(data["z"])
        node_attr = self.initial_linear(node_attr)
        # Perform message passing.
        for layer in self.layers:
            node_attr = layer(node_attr, edge_index, edge_attr, edge_sh)

        # Pool over nodes.
        global_attr = e3tools.scatter(
            node_attr,
            index=data["batch"],
            dim=0,
            dim_size=data.num_graphs,
        )

        global_attr = self.output_head(global_attr)

        if self.for_canon:
            gs_out = safe_gram_schmidt_to_rotation_matrix(global_attr)
            # reshape?
            return gs_out
        else:
            return global_attr
    

class NN_swiss_roll(nn.Module):
    def __init__(self, in_dim=3, hidden_dim=128, output_dim=2):
        super(NN_swiss_roll, self).__init__()
        self.fc1 = torch.nn.Linear(in_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = torch.nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x, **kwargs):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x
