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
from torch_geometric.utils import to_dense_batch, subgraph
import py3Dmol
from rdkit import Chem
import torch_geometric
import torch_geometric.datasets
import matplotlib.pyplot as plt
from datetime import datetime
import copy
import random
import math
import os

if torch.cuda.is_available():
  device = torch.device('cuda')
else:
  device = torch.device('cpu')

def generate_random_quaternion():
    rotation = R.random()  # Generate a random SO(3) rotation
    quaternion = rotation.as_quat()  # Convert to quaternion (x, y, z, w)
    return quaternion

def generate_many_random_quaternions(num):
    fixed_quaternions = np.zeros((num, 4)) # generating more than needed, but it's clean
    for i in range(num):
        fixed_quaternions[i] = generate_random_quaternion()
    return fixed_quaternions

def random_rotation_matrix():
    """
    Generate a random 3x3 rotation matrix in PyTorch.

    Returns:
        torch.Tensor: A 3x3 rotation matrix.
    """
    # Generate a random 3x3 matrix
    random_matrix = torch.randn(3, 3)

    # Perform QR decomposition to orthogonalize the matrix
    q, r = torch.linalg.qr(random_matrix)

    # Ensure the determinant is 1 (right-handed coordinate system)
    if torch.det(q) < 0:
        q[:, 2] *= -1  # Flip the sign of the third column if the determinant is -1

    return q

def canonicalize_points(points, method='closest'):
    """
    Canonicalize an N x 3 tensor of points using a rotation matrix derived
    from Gram-Schmidt orthogonalization of the two points with the greatest norm.

    Args:
        points (torch.Tensor): An N x 3 tensor containing points.
        method (str): 'closest' or 'PCA' or 'PCA_rand_flip' or 'smooth_sample'

    Returns:
        torch.Tensor: The canonicalized N x 3 tensor of points.
    """
    if points.size(1) != 3:
        raise ValueError("Input tensor must have dimensions N x 3.")
    
    # should I center the points first??
    centers = torch.sum(points, dim=0) / points.shape[0]
    points = points - centers

    if method == 'closest' or 'smooth' in method: # == 'smooth_sample':
        # Compute the norms of all points
        norms = torch.norm(points, dim=1)

        if method == 'closest':
            # Find the indices of the two points with the greatest norms
            top_indices = torch.topk(norms, 2).indices
            v1, v2 = points[top_indices[0]], points[top_indices[1]]
        elif method == 'smooth_sample':
            sampled_inds = torch.multinomial(norms, num_samples=2, replacement=False)
            v1 = points[sampled_inds[0]]
            v2 = points[sampled_inds[1]]
        elif method == 'smooth_proper_sample':
            sampled_ind = torch.multinomial(norms, num_samples=1)
            v1 = points[sampled_ind][0, :]
            u1 = v1 / torch.norm(v1)
            # print('v1', v1.shape, 'u1', u1.shape)
            # for v2 in points:
            #     print('v2 in points', v2.shape)
            #     break
            all_proj_onto_u1 = [(torch.dot(v2, u1) * u1) for v2 in points]
            proj_norms = [torch.norm(pp) for pp in all_proj_onto_u1] # set to 0 for sampled_ind
            proj_norms[sampled_ind] = 0
            sampled_ind2 = torch.multinomial(torch.tensor(proj_norms), num_samples=1)
            v2 = points[sampled_ind2][0, :]
            #print('v2', v2.shape, 'v1', v1.shape, 'u1', u1.shape)
            # print('sampled_ind', sampled_ind, 'sampled_ind2', sampled_ind2)
            # for i, elt in enumerate(norms):
            #     print(f'norms {i} {elt}')
            # for i, elt in enumerate(proj_norms):
            #     print(f'proj_norms {i} {elt}')
            if sampled_ind == sampled_ind2:
                print('error: sampled the same ind')



            # v2 = # sample prop to the norm of the ortho projection onto v1

        # Gram-Schmidt orthogonalization
        if torch.norm(v1) < 1e-5:
            print(f'Error: norm of v1 is too small {torch.norm(v1)}')
        u1 = v1 / torch.norm(v1)  # Normalize v1 to create u1
        proj_v2_u1 = (torch.dot(v2, u1) * u1)  # Projection of v2 onto u1
        u2 = (v2 - proj_v2_u1) / torch.norm(v2 - proj_v2_u1)  # Orthogonalize and normalize
        if torch.norm(v2 - proj_v2_u1) < 1e-5:
            print(f'Error: v1 and v2 are linearly dependent {torch.norm(v2 - proj_v2_u1)}')
        u3 = torch.linalg.cross(u1, u2)  # Compute u3 as orthogonal to both u1 and u2

        # Create the rotation matrix
        R = torch.stack([u1, u2, u3], dim=1)  # Each column is a basis vector
    elif 'PCA' in method:
        # Compute the covariance matrix
        centered_points = points
        cov_matrix = torch.matmul(centered_points.T, centered_points) / (points.shape[0] - 1)
        
        # Compute the eigenvalues and eigenvectors (PCA)
        eigenvalues, eigenvectors = torch.linalg.eigh(cov_matrix)
        
        # Sort eigenvectors by eigenvalues in descending order
        sorted_indices = torch.argsort(eigenvalues, descending=True)
        R = eigenvectors[:, sorted_indices]
        
        # Optionally flip signs randomly
        if 'rand' in method or 'flip' in method:
            for i in range(R.shape[1]):
                if random.choice([True, False]):
                    R[:, i] *= -1

    # Apply the rotation matrix to all points
    canonicalized_points = torch.matmul(points, R)

    return canonicalized_points

# Apply rotation to a molecule
def rotate_molecule(data, quaternion, mode='quaternion'):
    if mode == 'quaternion':
      rotation = R.from_quat(quaternion)
    else:
      rotation = R.from_matrix(quaternion)
    
    dev = data.pos.device
    rotation_matrix_torch = torch.tensor(rotation.as_matrix(), dtype=torch.float32, device=dev)

    # Step 4: Apply the rotation matrix
    rotated_positions = torch.einsum('ij,nj->ni', rotation_matrix_torch, data.pos) #torch.matmul(points, rotation_matrix_torch.T)

    data.pos = rotated_positions.clone().detach() #torch.tensor(rotated_positions, dtype=torch.float32).to(dev)
    return data

def canonicalize_molecule(data, method='closest'):
    rotated_positions = canonicalize_points(data.pos, method=method)
    if type(rotated_positions) == torch.Tensor:
        data.pos = rotated_positions
    else:
        data.pos = torch.tensor(rotated_positions, dtype=torch.float32)
    return data

### should actually make this go in the label operator??
def get_canon_with_network(canon_model,data,dataset_type):
    data = preprocess(data,dataset_type=dataset_type)
    outputs = canon_model(data) 
    # assume this outputs 1x0e+1x1e+1x2e for a general matrix
    tp_target = e3nn.o3.ReducedTensorProducts('ij', i=f'1o', j=f'1o')
    change_of_basis = tp_target.change_of_basis
    mat_output = torch.einsum('l,lij -> ij',outputs,change_of_basis)

    # Perform QR decomposition to orthogonalize the matrix
    # is this necessary?
    q, r = torch.linalg.qr(mat_output)

    # Ensure the determinant is 1 (right-handed coordinate system)
    if torch.det(q) < 0:
        q[:, 2] *= -1  # Flip the sign of the third column if the determinant is -1

    return q



def canonicalize_toy_circle(data, method="unit"):
    """
    Normalizes each 2D point to unit norm, then applies a scaling method.

    Parameters:
    - data (tuple of length 2):
        first is a (torch.Tensor): Shape (2,) for a single (x, y) point or (batch, 2) for a batch.
        second is either a single label or a batch of labels
    - method (str): Scaling method. Options:
        - "unit": Keep unit norm.
        - "random": Scale using a deterministic pseudo-random factor in [0,1] based on hashing.
        - "adversarial": Scale to 0.5 if x < 0, and to 1 if x >= 0.

    Returns:
    - torch.Tensor: Scaled points with the same shape as input.
    """

    # Normalize all points to unit norm
    #data = data[0] # ignore the label

    pts, labels = data
    norm = torch.norm(pts, dim=-1, keepdim=True)  # Compute Euclidean norm
    unit_pts = pts / norm  # Normalize to lie on the unit circle

    if method == "unit":
        return unit_pts, labels  # Already normalized, return as is

    elif method == "random":
        # Compute a deterministic pseudo-random scale in [0,1] based on a hash of the input
        hashed = torch.sin((unit_pts * 31.337).sum(dim=-1, keepdim=True))  # Deterministic pseudo-random scaling
        scale = (hashed - hashed.floor())  # Map to [0, 1]
        return unit_pts * scale, labels  # Scale the normalized data

    elif method == "adversarial":
        # Assign scale 0.5 if x < 0, else 1.0
        # change next line if batch to unit_data[:, 0:1]
        # scale = torch.where(unit_data < 0, 0.5, 1.0)  # 
        if unit_pts[0] < 0:
            scale = 0.5
        else:
            scale = 1.0 
        # Extract x, scale accordingly
        return unit_pts * scale, labels  # Scale the normalized data

    else:
        raise ValueError(f"Unknown method: {method}")

def transform_swiss_roll_batch(data, idx):
    # out of date - should include batch of labels
    # but, this fxn is unused, so no need to update yet

     # Suppose data is your (batch, 3) tensor on some device
    # e.g., data = torch.randn(batch_size, 3, device=device)

    # Sample 0 or 1 with equal probability for each batch element
    random_bits = torch.randint(0, 2, (data.shape[0],), device=data.device)

    # Set the last coordinate (i.e., column 2) to the sampled values
    data[:, 2] = random_bits
    return data

def transform_swiss_roll(data, idx):
    # is NOT memoized - different transform each time

    # INCLUDES label

     # Suppose data is your (batch, 3) tensor on some device
    # e.g., data = torch.randn(batch_size, 3, device=device)

    # Sample 0 or 1 with equal probability for each batch element
    coords = data[0]
    random_bit = torch.randint(0, 2, [1]).to(coords.device)

    # Set the last coordinate (i.e., column 2) to the sampled values
    coords[2] = random_bit

    return coords, data[1]


def canonicalize_swiss_roll(data, idx, method=None):
    points, labels = data
    if method == 'vanilla':
        points[:, 2] = 0.0 # vanilla swiss roll
    elif method == 'label':
        points[:, 2] = idx.float() # z the same as label
    else:
        raise ValueError(f"Unknown method: {method}")
    return points, labels

def plot_decision_boundary(model, dataloader, savename, resolution=200, title=None):
    # the problem is that this function is not using the dataloader, which is unfortunately what it should do
    # add tomorrow I suppose

    print('savename', savename)
    model.eval()  # Set model to evaluation mode

    # Define grid range
    x_min, x_max = -1.2, 1.2 #dataset.data[:, 0].min() - 0.2, dataset.data[:, 0].max() + 0.2
    y_min, y_max = -1.2, 1.2 #dataset.data[:, 1].min() - 0.2, dataset.data[:, 1].max() + 0.2
    
    # Create a mesh grid
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution),
                         np.linspace(y_min, y_max, resolution))
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    
    # Convert grid to torch tensor and predict
    grid_tensor = torch.tensor(grid_points, dtype=torch.float32)
    with torch.no_grad():
        grid_preds = model(grid_tensor.to(device)).argmax(dim=1).cpu().numpy()
    
    # Reshape predictions into grid shape
    zz = grid_preds.reshape(xx.shape)

    # Predict labels for dataset points
    all_preds = []
    all_data = []
    for data, label in dataloader:
        all_data.append(data)
        with torch.no_grad():
            data_preds = model(data.to(device)).argmax(dim=1).cpu().numpy() # dataset.data.to(device)
            all_preds.append(data_preds)
    data_preds = np.concatenate(all_preds, 0)
    data = torch.cat(all_data, 0)

    # Plot decision boundary
    plt.figure()
    plt.contourf(xx, yy, zz, alpha=0.3, cmap=plt.cm.coolwarm)

    # Plot dataset points colored by predicted labels
    X = data.numpy() # dataset.data
    plt.scatter(X[:, 0], X[:, 1], c=data_preds, cmap=plt.cm.coolwarm, edgecolors='k')

    theta = np.linspace(0, 2 * np.pi, 1000)
    circle_x = np.cos(theta)
    circle_y = np.sin(theta)

    # Plot the circle as a smooth line
    plt.plot(circle_x, circle_y, color='red', linewidth=2, label='Unit Circle')

    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")
    if title is None:
        plt.title("Learned Decision Boundary (Points Colored by Predicted Labels)")
    else:
        plt.title(title)
    if savename is None:
        plt.show()
    else:
        plt.savefig(savename)
        plt.close()



def init_weights(module):
    if isinstance(module, nn.Linear):
        # Example: Kaiming Uniform initialization (non-zero by default)
        nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
        if module.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(module.bias, -bound, bound)
    
    # Add additional initializations if needed:
    # elif isinstance(module, nn.Conv2d): ...

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def normalize_quaternions(q):
  nrms = torch.norm(q, dim=1)
  q = q / nrms.unsqueeze(1).repeat(1, q.shape[1])
  return q

def quaternion_loss(q1, q2):
  # q1 and q2 are batch x 4
  q1, q2 = normalize_quaternions(q1), normalize_quaternions(q2)
  inner_prods = torch.abs(torch.sum(q1 * q2, 1)).clamp(0, 1.0)
  acs = torch.arccos(inner_prods)
  return torch.mean(acs)

def normalized_mse(a, b):
  return torch.linalg.norm(a-b) / torch.linalg.norm(a)

def classification_loss(outputs, targets):
  # outputs is batch x num_classes
  # targets is batch, array of integers
  total = targets.size(0)
  _, predicted = torch.max(outputs, 1)
  correct = (predicted == targets).sum().item()
  test_acc = 100 * correct / total
  return test_acc

def apply_canon_to_pair(canon_model, data):
    # data is a pair of x, y
    x, y = data
    cx = canon_model(x)
    return cx, y

def apply_canon_just_to_data(canon_model, data):
    # data is "raw", no label
    return canon_model(data)

# no longer used!!
def apply_fwd_pass(model, data, dataset_type="qm9", max_nodes=29,filter_mol=None):
    if 'Transformer' in str(type(model)):
        x, mask = preprocess(data, dataset_type = dataset_type, max_nodes=max_nodes,filter_mol=filter_mol) # x is just node features, nothing edgy
        outputs = model(x, mask=mask)
    elif 'MLP' in str(type(model)):
        x = preprocess_data_for_MLP(data)
        outputs = model(x.view(x.shape[0], -1))
    elif 'GNN' in str(type(model)):
        ### note data.z should probably be one hot encoded
        data.x = torch.cat([data.x,data.pos], dim=1)
        outputs = model(data.x,data.edge_index,data.edge_attr,data.batch)
    elif 'E3' in str(type(model)):
        data = preprocess(data,dataset_type=dataset_type)
        outputs = model(data)
    elif 'Graphormer' in str(type(model)):
        x,mask = preprocess(data, dataset_type = dataset_type, max_nodes=max_nodes,filter_mol=filter_mol)
        atoms = x[:,:,0]
        pos = x[:,:,1:]
        outputs = model(atoms.long(),pos,mask)  # Forward pass
    else:
        outputs = model(data) # does data include label, or not? 
    return outputs

def ignore_qm9_weird_molecules(base_dataset):
    '''
    Filters out molecules that are not physical in the QM9 dataset. 
    '''
    ### TODO implement this function, or maybe don't need to?
    return NotImplementedError("This function is not implemented yet.")

def normalize_outputs(arr, means, stds):
    # arr is N by d
    # means is 1 x d, stds is 1 x d

    return (arr - means) / stds

def unnormalize_outputs(arr, means, stds): 
    # arr is N by d
    # means is 1 x d, stds is 1 x d
    return (arr * stds) + means

def qm9_regression_mae(outputs, targets, means, stds, normalize=True):
    if not normalize:
        unnorm_outputs = outputs
        unnorm_targets = targets
    else:
        means = means.to(outputs.device)
        stds = stds.to(outputs.device)
        unnorm_outputs = unnormalize_outputs(outputs, means, stds)
        unnorm_targets = unnormalize_outputs(targets, means, stds)
    
    mae_per_batch = torch.abs(unnorm_outputs - unnorm_targets)
    return torch.mean(mae_per_batch, 0)

def is_rotation_matrix(R: torch.Tensor, atol=1e-5) -> bool:
    """
    Checks if a 3x3 matrix is a valid rotation matrix.
    Args:
        R: Tensor of shape (3, 3)
        atol: Absolute tolerance for floating point comparison
    Returns:
        True if R is a rotation matrix, False otherwise
    """
    if R.shape != (3, 3):
        return False
    should_be_identity = R.T @ R
    I = torch.eye(3, dtype=R.dtype, device=R.device)
    is_orthogonal = torch.allclose(should_be_identity, I, atol=atol)
    has_det_one = torch.allclose(torch.det(R), torch.tensor(1.0, dtype=R.dtype, device=R.device), atol=atol)
    return is_orthogonal and has_det_one

def batch_is_rotation_matrix(R_batch: torch.Tensor, atol=1e-5) -> torch.Tensor:
    """
    Checks if each matrix in a batch is a valid rotation matrix.
    Args:
        R_batch: Tensor of shape (batch_size, 3, 3)
        atol: Absolute tolerance for floating point comparison
    Returns:
        Boolean tensor of shape (batch_size,) where each element is True if the corresponding matrix is a rotation matrix
    """
    batch_size = R_batch.shape[0]
    I = torch.eye(3, dtype=R_batch.dtype, device=R_batch.device)
    is_orthogonal = torch.allclose(R_batch @ R_batch.transpose(1, 2), I[None, :, :], atol=atol)
    dets = torch.det(R_batch)
    has_det_one = torch.allclose(dets, torch.ones_like(dets), atol=atol)
    return is_orthogonal and has_det_one  # returns bool not tensor

# If you want to return per-matrix bool tensor, instead do:
def batch_is_rotation_matrix_elementwise(R_batch: torch.Tensor, atol=1e-5) -> torch.Tensor:
    """
    Elementwise check: returns a boolean tensor indicating which matrices are valid rotation matrices.
    """
    I = torch.eye(3, dtype=R_batch.dtype, device=R_batch.device).expand(R_batch.shape[0], -1, -1)
    orthogonality_check = torch.allclose(R_batch @ R_batch.transpose(1, 2), I, atol=atol)
    det_check = torch.isclose(torch.det(R_batch), torch.tensor(1.0, dtype=R_batch.dtype, device=R_batch.device), atol=atol)
    return orthogonality_check & det_check

def average_rotation_angle(rot1: torch.Tensor, rot2: torch.Tensor, to_float=True) -> torch.Tensor:
    """
    Computes the average rotation angle (in radians) between corresponding rotation matrices.
    
    Args:
        rot1: Tensor of shape (B, 3, 3)
        rot2: Tensor of shape (B, 3, 3)
    
    Returns:
        Scalar tensor: average angle in radians
    """
    assert rot1.shape == rot2.shape and rot1.shape[1:] == (3, 3), "Inputs must be B x 3 x 3 rotation matrices"
    
    R_rel = torch.matmul(rot1.transpose(1, 2), rot2)  # shape: (B, 3, 3)
    trace = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]  # shape: (B,)
    cos_theta = (trace - 1) / 2
    cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
    angles = torch.acos(cos_theta)  # shape: (B,)
    degree_angles = angles * 180 /(2 * torch.pi)

    mn = degree_angles.mean()
    if to_float:
        return float(mn.data)
    else:
        return mn

def rotation_error(outputs, targets, check_rot=False, to_float=True):
    # outputs and targets are each assumed to be batch x 9
    # have been output by gram-schmidt process
    batch, d = outputs.shape
    if d != 9:
        print('Error: outputs is shape', outputs.shape, 'but was expecting batch x 9')
    rot1 = outputs.reshape(batch, 3, 3)
    rot2 = targets.reshape(batch, 3, 3)

    # make sure they are rotation matrices
    if check_rot:
        print('outputs are rotations?', batch_is_rotation_matrix(rot1))
        print('targets are rotations?', batch_is_rotation_matrix(rot2))
    
    return average_rotation_angle(rot1, rot2, to_float=to_float)


def check_equivariance(train_loader, model):

    counter = 0
    for batch in train_loader:
        data, expected = batch
        data, expected = data.to(device), expected.to(device)
        outputs = apply_fwd_pass(model, data)
    
        # canon_data = canonicalize_molecule(data) # change this to apply a random rotation!
        # outputs_on_canon = apply_fwd_pass(model, canon_data)

        quaternion = generate_random_quaternion()
        rot_data = rotate_molecule(data, quaternion, mode='quaternion')
        outputs_on_rot = apply_fwd_pass(model, rot_data)
    
        print(f'Equivariance Difference: {torch.linalg.norm(outputs - outputs_on_rot)}')
        counter += 1
        if counter > 10:
            break

def normalize_outputs(arr, means, stds):
    # arr is N by d
    # means is 1 x d, stds is 1 x d

    return (arr - means) / stds

def unnormalize_outputs(arr, means, stds): 
    # arr is N by d
    # means is 1 x d, stds is 1 x d
    return (arr * stds) + means
'''
def qm9_regression_mae(outputs, targets, means, stds):
    means = means.to(outputs.device)[:,7:8]
    stds = stds.to(outputs.device)[:,7:8]
    unnorm_outputs = unnormalize_outputs(outputs, means, stds)
    unnorm_targets = unnormalize_outputs(targets, means, stds)
    mae_per_batch = torch.abs(unnorm_outputs - unnorm_targets)
    return torch.mean(mae_per_batch, 0)
'''

def smush_for_MLP(tensor_list):
    """
    Flattens and concatenates a list/tuple of tensors along the batch dimension,
    preparing for input to an MLP.

    Args:
        tensor_list (list or tuple of torch.Tensor): Each tensor must have shape (B, ...),
            and all tensors must share the same batch size B.

    Returns:
        torch.Tensor of shape (B, D), where D is the sum of flattened dimensions.
    """
    if not isinstance(tensor_list, (list, tuple)):
        raise TypeError("Input must be a list or tuple of tensors.")

    batch_size = tensor_list[0].shape[0]
    flattened = []

    for t in tensor_list:
        if not isinstance(t, torch.Tensor):
            raise TypeError("All elements must be torch.Tensors.")
        if t.shape[0] != batch_size:
            raise ValueError("All tensors must have the same batch size in dim 0.")
        flattened.append(t.reshape(batch_size, -1))

    return torch.cat(flattened, dim=1)

# Data Preparation
def preprocess(data, dataset_type="qm9", max_nodes=29, filter_mol='None', needs_edge_index=False):
    """
    Converts data to padded batch format with mask. 
    Note the edge_index for if it's a graph based model with the QM9 dataset.
    """

    if dataset_type == "qm9_e3nn" or (dataset_type == "qm9_atomic" and needs_edge_index):
        import e3tools
        data.edge_index = e3tools.radius_graph(data.pos, 5.0, data.batch)
        return data

    if dataset_type == "qm9_point_clouds":
        pos, mask = to_dense_batch(data.pos, batch=data.batch, max_num_nodes=max_nodes)
        return pos, mask

    if dataset_type in ["qm9", "local_qm9", "qm9_atomic"]:
        node_feats = torch.cat((data.z[:, None], data.pos), dim=1)
        node_features, mask = to_dense_batch(node_feats, batch=data.batch, max_num_nodes=max_nodes)
        return node_features, mask

    elif dataset_type == "md17":
        node_features = torch.cat((data.z[:, None], data.pos), dim=1)
        node_features, mask = to_dense_batch(node_features, batch=data.batch)
        return node_features, mask

    elif dataset_type == "oc20":
        if filter_mol != 'None':
            mask = data.tags == filter_mol
            pos = data.pos[mask]
            atom_types = data.atomic_numbers[mask]
            batch = data.batch[mask]
        else:
            pos = data.pos
            atom_types = data.atomic_numbers
            batch = data.batch

        node_features = torch.cat((atom_types[:, None], pos), dim=1)
        node_features, mask = to_dense_batch(node_features, batch=batch)
        return node_features, mask

    elif dataset_type == "toycircle":
        return data

    else:
        raise ValueError(f"unsupported dataset type: {dataset_type}")

def pad_features(data, max_nodes, input_dim):
    # this needs to be fixed to work with a batch...
    """
    Pad the node features of a molecule to have a fixed number of nodes.
    """
    num_nodes = data.x.size(0)  # Number of nodes in the graph
    padded_features = torch.zeros((max_nodes, input_dim))
    padded_features[:num_nodes, :] = data.x
    return padded_features

# Custom transform to prepare data for the MLP
def preprocess_data_for_MLP(data, max_nodes=29, input_dim=11):
    """
    Preprocess a qm9 sample to pad features and remove edge information.
    """
    padded_x = pad_features(data, max_nodes=max_nodes, input_dim=input_dim)
    return padded_x

def new_empty_dict(existing_dict, value=[]): 
    # make a new dictionary with the same keys as existing_dict and each value equal to value
    new_dict = {}
    for ky, _ in existing_dict.items():
        new_dict[ky] = value
        if hasattr(value, 'copy'):
            new_dict[ky] = value.copy()
        else:
            new_dict[ky] = value  
    return new_dict

def simple_loss_plot(dct, savename, show=False, xlabel='Epoch', ylabel='Loss'):
    plt.figure()
    try:
        for ky, val in dct.items():
            if len(val) == 0:
                continue
            if isinstance(val, list) and isinstance(val[0], torch.Tensor):
                # Check if tensor has more than one element
                if val[0].numel() > 1:
                    # For multi-output case, choose the 7th if it exists
                    # This is how it was before, probably should change this
                    if val[0].numel() > 7:
                        val = [elt.cpu()[7].item() for elt in val]
                    else:
                        print(f"⚠️ Skipping key '{ky}' – tensor too short for index 7")
                        continue
                else:
                    val = [elt.item() for elt in val]
            plt.plot(val, label=ky)
    except Exception as e:
        print(val)
        print('plotting failed', e)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.savefig(savename)
    if show:
        plt.show()


def plot_results(results, save_prefix, aux_criteria, show=False):
    loss_dict = {'train': results['train_losses'], 'val': results['val_losses'], 'test': results['test_losses']}
    simple_loss_plot(loss_dict, savename=f'{save_prefix}_losses.pdf')

    for ky in aux_criteria.keys():
        loss_dict = {'train': results[f'train_{ky}'], 'val': results[f'val_{ky}'], 'test': results[f'test_{ky}']}
        simple_loss_plot(loss_dict, savename=f'{save_prefix}_{ky}.pdf', ylabel=ky)

def get_timestamp_for_filename():
    """
    Get the current date and time as a string suitable for use in file names.
    Returns:
        str: A timestamp string in the format YYYY-MM-DD_HH-MM-SS.
    """
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

def get_qm9_ind(target = "U0"):
    target_names = [
    "mu", "alpha", "homo", "lumo", "gap", "r2", "zpve",
    "U0", "U", "H", "G", "Cv",
    "U0_atom", "U_atom", "H_atom", "G_atom", "A", "B", "C",
    ]
    if target in target_names:
        property_to_index = {name: i for i, name in enumerate(target_names)}
        prop_idx = property_to_index[target]
        return prop_idx
    else:
        raise ValueError(f"Unknown target: {target}. Available targets are: {target_names}")
    
def get_qm9_means_stds(qm9dataset,target="All"):
    try:
        if target == "All":
            means = qm9dataset.y.mean(dim=0, keepdim=True)
            stds = qm9dataset.y.std(dim=0, keepdim=True)
        else:
            prop_idx = get_qm9_ind(target)
            means = qm9dataset.y[:, prop_idx].mean(dim=0, keepdim=True).view(1,1)
            stds = qm9dataset.y[:, prop_idx].std(dim=0, keepdim=True).view(1,1)
    except:
        means = torch.zeros((1, 19)) if target == "All" else torch.zeros((1, 1))
        stds = torch.zeros((1, 19)) if target == "All" else torch.zeros((1, 1))
    return means, stds

def get_qm9_atomic_means_stds(qm9dataset, target="All"):
    included_idxs, excluded_idxs = qm9dataset.included_idxs, qm9dataset.excluded_idxs
    try:
        all_y = []
        for ind in included_idxs:
            data = qm9dataset[ind]
            y = data.y
            if y.dim() == 1:
                y = y.view(1, -1)
            all_y.append(y)
        all_y = torch.cat(all_y, dim=0)  # shape: [N, 19] or [N, 20]

        if target == "All":
            means = all_y.mean(dim=0, keepdim=True)
            stds = all_y.std(dim=0, keepdim=True)
        else:
            prop_idx = get_qm9_ind(target)
            means = all_y[:, prop_idx].mean(dim=0, keepdim=True).view(1,1)
            stds = all_y[:, prop_idx].std(dim=0, keepdim=True).view(1,1)
    except Exception as e:
        print(f"[Warning] Failed to compute stats: {e}")
        if target == "All":
            means = torch.zeros((1, all_y.shape[1] if 'all_y' in locals() else 19))
            stds = torch.zeros((1, all_y.shape[1] if 'all_y' in locals() else 19))
        else:
            means = torch.zeros((1, 1))
            stds = torch.zeros((1, 1))

    return means, stds



def get_md17_means_stds(md17dataset):
    means = md17dataset.data.energy.mean(dim=0, keepdim=True)
    stds = md17dataset.data.energy.std(dim=0, keepdim=True)
    return means, stds

def get_oc20_means_stds(oc20dataset):
    means = oc20dataset.energy.mean(dim=0, keepdim=True)
    stds = oc20dataset.energy.std(dim=0, keepdim=True)
    return means, stds

def get_label_g_from_gx(data, transform_return_g_operator):
    # does NOT support memoization, only randomized transforms, because idx isn't passed in to the label operator
    transformed_data, g = transform_return_g_operator(data, -1)

    dev = data.pos.device
    rotation_matrix_vectorized_torch = torch.tensor(g.as_matrix(), dtype=torch.float32, device=dev).reshape(-1)

    return transformed_data, rotation_matrix_vectorized_torch # may want to change this

def get_label_from_qm9_element(data, means, stds, target = "All"): # 4:16
    # adding predicting a particular target or not
    if target == "All":
        label = (data.y[0, :] - means[0, :]) / stds[0, :]
        return data, label # previously was just label
    else:
        prop_idx = get_qm9_ind(target)
        label = (data.y[0, prop_idx] - means[0,:]) / stds[0,:]
        return data, label

def get_label_from_qm9_element_atomic(data, means, stds, target="All"):
    if target == "All":
        label = (data.y - means) / stds
    else:
        prop_idx = get_qm9_ind(target)
        label = (data.y[:, prop_idx] - means[0, :]) / stds[0, :]
    return data, label

def get_label_from_md17_element(data, means, stds):
    label = (data.energy - means) / stds
    return data, label

def get_label_from_oc20_element(data, idx):
    label = data[idx].energy
    return data, label

def get_label_from_toy_circle_element(data):
    label = data[1]
    return data[0], label


def get_label_from_swiss_roll_element(data):
    label = data[1]
    return data[0], label

def memoized_rotation(data, idx, fixed_quaternions):
    qlen = len(fixed_quaternions)
    if idx > qlen:
        idx = random.randint(0, qlen - 1)
    new_data = rotate_molecule(data, fixed_quaternions[idx % qlen])
    return new_data

def randomized_rotation(data, idx, fixed_quaternions, return_g=False):
    total = len(fixed_quaternions)
    id_use = int(torch.randint(total, (1,)))
    new_data = rotate_molecule(data, fixed_quaternions[id_use])
    if return_g:
        return new_data, R.from_quat(fixed_quaternions[id_use])
    else:
        return new_data

def center_coords(coords):
    center = torch.sum(coords, 0) / 3
    centered_coords = coords - center.view(1,3)
    return centered_coords

def compute_PCA(coords, center=True):
    # n x 3
    if center:
        coords = center_coords(coords)
    XXT = torch.matmul(coords.permute(1,0), coords)
    U,S,V = torch.svd(XXT)
    return U, S, V

def is_planar(coords, cutoff=1e-3):
    U, S, V = compute_PCA(coords)
    if torch.min(S) < cutoff:
        return True, S
    else:
        return False, S

def to_rdkit_molecule(data: torch_geometric.data.Data) -> Chem.Mol:
    """
    Convert a PyTorch Geometric graph to an RDKit molecule using only atom types
    and positions (no edge/bond information).

    Args:
        data: A PyTorch Geometric Data object containing:
            - species: Node features tensor where each row represents an atom type
            - pos: Node position coordinates (N x 3 tensor)

    Returns:
        mol: RDKit Molecule object
    """
    # Create empty editable mol object
    mol = Chem.RWMol()

    # Add atoms
    atomic_numbers = data["z"]
    atom_idxs = []
    for atomic_num in atomic_numbers:
        atom = Chem.Atom(int(atomic_num))
        idx = mol.AddAtom(atom)
        atom_idxs.append(idx)

    # Convert to non-editable molecule
    mol = mol.GetMol()

    # Create a conformer to store 3D positions
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, position in enumerate(data["pos"]):
        x, y, z = position.tolist()
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))

    mol.AddConformer(conf)

    # add bonds as edges?
    mol = Chem.RWMol(mol)
    num_edges = int(data.edge_index.shape[1])
    for e in range(num_edges):
        a, b = data.edge_index[0,e], data.edge_index[1,e]
        if a<b:
            mol.AddBond(atom_idxs[a], atom_idxs[b], Chem.BondType.SINGLE)

    
    return mol

def qm9_species_to_atomic_numbers(z):
    qm9_atomic_numbers = np.array([1, 6, 7, 8, 9])
    return qm9_atomic_numbers[z]

def visualize_qm9_atomic_data(data, savename=None):
    from openbabel import pybel
    # Prepare the XYZ string exactly as before
    # note the QM9 atomic dataset has species instead of the raw atomic numbers
    atom_numbers = qm9_species_to_atomic_numbers(data.z)
    xyz_lines = [f"{len(data.z)}\n\n"]
    for z_val, coord in zip(atom_numbers, data.pos):
        sym = Chem.GetPeriodicTable().GetElementSymbol(int(z_val))
        xyz_lines.append(f"{sym} {coord[0]:.4f} {coord[1]:.4f} {coord[2]:.4f}\n")
    xyz_str = "".join(xyz_lines)

    # Read molecule from XYZ string directly with pybel.readstring()
    mol_ob = pybel.readstring("xyz", xyz_str)

    # Convert to MOL format string
    mol_block_str = mol_ob.write("mol")

    # Load into RDKit from MOL block string
    mol = Chem.MolFromMolBlock(mol_block_str, removeHs=False)

    #print(f"# atoms: {mol.GetNumAtoms()}, # bonds: {mol.GetNumBonds()}")

    # Visualize with py3Dmol
    view = py3Dmol.view(
        data=Chem.MolToMolBlock(mol),  # Convert the RDKit molecule for py3Dmol
        style={"stick": {}, "sphere": {"scale": 0.3}}
    )
    view.zoomTo()
    if savename is not None:
        view.show()
        with open(savename, 'wb') as f:
            f.write(view.png().decode('base64'))
        
    else:
        view.show()

def visualize_qm9_data(data, savename=None):
    mol = to_rdkit_molecule(data)
    view = py3Dmol.view(
        data=Chem.MolToMolBlock(mol),  # Convert the RDKit molecule for py3Dmol
        style={"stick": {}, "sphere": {"scale": 0.3}}
    )
    view.zoomTo()

    if savename is not None:
        view.show()
        with open(savename, 'wb') as f:
            f.write(view.png().decode('base64'))
        
    else:
        view.show()

def get_neighborhood_data(data, node_idx, idx_to_use=None, verbose=False):    
    
    # Extract the local subgraph
    mask = (data.edge_index[0] == node_idx) | (data.edge_index[1] == node_idx)
    neighbor_nodes = data.edge_index[:, mask].unique()
    neighbor_nodes_bool = torch.zeros(data.x.shape[0]).bool()
    neighbor_nodes_bool[neighbor_nodes] = True
    
    # Get the subgraph of neighbors
    sub_edge_index, node_map = subgraph(neighbor_nodes, data.edge_index, relabel_nodes=True)
    
    # -----------------------------
    # Step 2: Extract Node and Edge Features
    # -----------------------------
    # Subselect node features
    sub_x = data.x[neighbor_nodes]  # Keep only the relevant nodes' features
    
    # Subselect edge features based on the new subgraph
    edge_mask = mask.nonzero().squeeze()  # Indices of edges in the original graph
    sub_edge_attr = data.edge_attr[edge_mask] if data.edge_attr is not None else None
    
    # -----------------------------
    # Step 3: Create New Data Object
    # -----------------------------
    # sub_data = copy.deepcopy(data)
    # sub_data.x = sub_x
    # sub_data.edge_index = sub_edge_index
    # sub_data.edge_attr = sub_edge_attr
    # sub_data.pos = data.pos[neighbor_nodes, :]
    # sub_data.z = data.z[neighbor_nodes]

    if idx_to_use == None:
        idx_to_use = data.idx 
    else:
        idx_to_use = idx_to_use
    sub_data = torch_geometric.data.Data(
        x=sub_x, 
        edge_index=sub_edge_index, 
        edge_attr=sub_edge_attr,
        pos=data.pos[neighbor_nodes, :],
        z=data.z[neighbor_nodes],
        smiles=data.smiles,
        name=data.name,
        idx=idx_to_use,
        y=data.y  # Keep the same target label
    )

    # Data(x=sub_x, edge_index=sub_edge_index, edge_attr=sub_edge_attr, pos=, z=, y=data.y)
    
    if verbose:
        print("Neighbors:", neighbor_nodes.tolist())
        print("Subgraph Edges:\n", sub_edge_index)

    return sub_data

def extract_neighborhood_graphs(data, k=5):
    """Extracts local neighborhood graphs from a molecule graph."""
    graphs = []
    num_nodes = data.x.size(0)

    for node_idx in range(num_nodes):
        # Find the k-hop subgraph for the given node
        edge_index, _, mask = torch_geometric.utils.subgraph(subset=[node_idx], edge_index=data.edge_index, relabel_nodes=True, return_edge_mask=True)

        print('edge_index', edge_index.shape, 'mask', mask.shape)
        
        # Create a new data object for the subgraph
        sub_data = torch_geometric.data.Data(
            x=data.x[mask], 
            edge_index=edge_index, 
            y=data.y  # Keep the same target label
        )
        graphs.append(sub_data)

    return graphs


def get_neighborhood_data_atomic_datasets(data, node_idx, idx_to_use=None, verbose=False):    
    
    # Extract the local subgraph
    mask = (data.edge_index[0] == node_idx) | (data.edge_index[1] == node_idx)
    neighbor_nodes = data.edge_index[:, mask].unique()
    neighbor_nodes_bool = torch.zeros(data.pos.shape[0]).bool()
    neighbor_nodes_bool[neighbor_nodes] = True
    
    # Get the subgraph of neighbors
    sub_edge_index, node_map = subgraph(neighbor_nodes, data.edge_index, relabel_nodes=True)
    
    # -----------------------------
    # Step 2: Extract Node and Edge Features
    # -----------------------------
    # Subselect node features
    #sub_x = data.x[neighbor_nodes]  # Keep only the relevant nodes' features
    
    # Subselect edge features based on the new subgraph
    edge_mask = mask.nonzero().squeeze()  # Indices of edges in the original graph
    #sub_edge_attr = data.edge_attr[edge_mask] if data.edge_attr is not None else None
    
    # -----------------------------
    # Step 3: Create New Data Object
    # -----------------------------
    # sub_data = copy.deepcopy(data)
    # sub_data.x = sub_x
    # sub_data.edge_index = sub_edge_index
    # sub_data.edge_attr = sub_edge_attr
    # sub_data.pos = data.pos[neighbor_nodes, :]
    # sub_data.z = data.z[neighbor_nodes]

    if idx_to_use == None:
        idx_to_use = data.idx 
    else:
        idx_to_use = idx_to_use
    sub_data = torch_geometric.data.Data(
        #x=sub_x, 
        edge_index=sub_edge_index, 
        #edge_attr=sub_edge_attr,
        pos=data.pos[neighbor_nodes, :],
        z=data.z[neighbor_nodes],
        #smiles=data.smiles,
        #name=data.name,
        idx=idx_to_use,
        y=data.y  # Keep the same target label
    )

    # Data(x=sub_x, edge_index=sub_edge_index, edge_attr=sub_edge_attr, pos=, z=, y=data.y)
    
    if verbose:
        print("Neighbors:", neighbor_nodes.tolist())
        print("Subgraph Edges:\n", sub_edge_index)

    return sub_data

def extract_neighborhood_graphs(data, k=5):
    """Extracts local neighborhood graphs from a molecule graph."""
    graphs = []
    num_nodes = data.x.size(0)

    for node_idx in range(num_nodes):
        # Find the k-hop subgraph for the given node
        edge_index, _, mask = torch_geometric.utils.subgraph(subset=[node_idx], edge_index=data.edge_index, relabel_nodes=True, return_edge_mask=True)

        print('edge_index', edge_index.shape, 'mask', mask.shape)
        
        # Create a new data object for the subgraph
        sub_data = torch_geometric.data.Data(
            x=data.x[mask], 
            edge_index=edge_index, 
            y=data.y  # Keep the same target label
        )
        graphs.append(sub_data)

    return graphs


def remove_uncharacterized_molecules(
    root_dir: str,
):
    """Remove molecules from the Atomic QM9 dataset that are uncharacterized.
    Removing file clean-up in case multiple runs are done in parallel (may encounter file lock errors).
    """
    from atomic_datasets.utils import download_url
    def is_int(string: str) -> bool:
        try:
            int(string)
            return True
        except:
            return False

    print("Dropping uncharacterized molecules.")
    gdb9_url_excluded = "https://springernature.figshare.com/ndownloader/files/3195404"
    gdb9_txt_excluded = download_url(gdb9_url_excluded, root_dir)

    # First, get list of excluded indices.
    excluded_strings = []
    with open(gdb9_txt_excluded) as f:
        lines = f.readlines()
        excluded_strings = [line.split()[0] for line in lines if len(line.split()) > 0]

    excluded_idxs = [int(idx) - 1 for idx in excluded_strings if is_int(idx)]

    assert len(excluded_idxs) == 3054, (
        f"There should be exactly 3054 excluded molecule. Found {len(excluded_idxs)}"
    )

    # Now, create a list of included indices.
    Ngdb9 = 133885
    included_idxs = np.array(sorted(list(set(range(Ngdb9)) - set(excluded_idxs))))
    return included_idxs, excluded_idxs
