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
from torch_geometric.utils import to_dense_batch
import py3Dmol
from rdkit import Chem
import torch_geometric
import torch_geometric.datasets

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

def canonicalize_points(points):
    """
    Canonicalize an N x 3 tensor of points using a rotation matrix derived
    from Gram-Schmidt orthogonalization of the two points with the greatest norm.

    Args:
        points (torch.Tensor): An N x 3 tensor containing points.

    Returns:
        torch.Tensor: The canonicalized N x 3 tensor of points.
    """
    if points.size(1) != 3:
        raise ValueError("Input tensor must have dimensions N x 3.")

    # Compute the norms of all points
    norms = torch.norm(points, dim=1)

    # Find the indices of the two points with the greatest norms
    top_indices = torch.topk(norms, 2).indices
    v1, v2 = points[top_indices[0]], points[top_indices[1]]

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

    # Apply the rotation matrix to all points
    canonicalized_points = torch.matmul(points, R)

    return canonicalized_points

# Apply rotation to a molecule
def rotate_molecule(data, quaternion, mode='quaternion'):
    if mode == 'quaternion':
      rotation = R.from_quat(quaternion)
    else:
      rotation = R.from_matrix(quaternion)

    #rotated_positions = rotation.apply(data.pos.cpu().numpy())  # Rotate atomic positions
    
    dev = data.pos.device
    rotation_matrix_torch = torch.tensor(rotation.as_matrix(), dtype=torch.float32, device=dev)

    # Step 4: Apply the rotation matrix
    rotated_positions = torch.einsum('ij,nj->ni', rotation_matrix_torch, data.pos) #torch.matmul(points, rotation_matrix_torch.T)

    data.pos = torch.tensor(rotated_positions, dtype=torch.float32).to(dev)
    return data

def canonicalize_molecule(data):
    rotated_positions = canonicalize_points(data.pos)
    data.pos = torch.tensor(rotated_positions, dtype=torch.float32)
    return data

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
  total = targets.size(0)
  _, predicted = torch.max(outputs, 1)
  correct = (predicted == targets).sum().item()
  test_acc = 100 * correct / total
  return test_acc

def apply_fwd_pass(model, data, max_nodes=29):
    if 'Transformer' in str(type(model)):
        x, mask = preprocess_qm9(data, max_nodes=max_nodes) # x is just node features, nothing edgy
        outputs = model(x, mask=mask)
    elif 'MLP' in str(type(model)):
        x = preprocess_data_for_MLP(data)
        outputs = model(x.view(x.shape[0], -1))
    else:
        outputs = model(data)
    return outputs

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

# Data Preparation
def preprocess_qm9(data, max_nodes=29):
    """
    Converts data to padded batch format with mask.
    """
    node_feats = torch.cat((data.x, data.pos), 1) # new addition
    node_features, mask = to_dense_batch(node_feats, batch=data.batch, max_num_nodes=max_nodes)
    return node_features, mask

def pad_features(data, max_nodes, input_dim):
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
    Preprocess a QM9 sample to pad features and remove edge information.
    """

    node_feats = torch.cat((data.x, data.pos), 1)
    inputs, _ = to_dense_batch(x=node_feats, batch=data.batch, fill_value=0, max_num_nodes=max_nodes)
    return inputs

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

def visualize_qm9_data(data):
    mol = to_rdkit_molecule(data)
    view = py3Dmol.view(
        data=Chem.MolToMolBlock(mol),  # Convert the RDKit molecule for py3Dmol
        style={"stick": {}, "sphere": {"scale": 0.3}}
    )
    view.zoomTo()
    view.show()

def normalize_outputs(arr, means, stds):
    dev = arr.device
    # arr is batch by 12
    # returns something batch by 12
    return (arr - means[:, 4:16].to(dev)) / stds[:, 4:16].to(dev)

def unnormalize_outputs(arr, means, stds):
    dev = arr.device
    return (arr * stds[:, 4:16].to(dev)) + means[:, 4:16].to(dev)