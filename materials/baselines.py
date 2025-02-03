import torch
import numpy as np
from datasets import *
from torch_geometric.loader import DataLoader
from scipy.spatial.distance import cdist
#from geomloss import SamplesLoss
#import ot
# from pytorch3d.ops import knn_points
from scipy.spatial import cKDTree
import utils
from scipy.spatial.distance import directed_hausdorff

# 1, further accelerate the computation of mmd?
# 2, pytorch3d.ops.knn_points is not working? would this accelerate the computation of mmd?
# 3, mmd sometimes get negative even samples are ro, why? may be difference between U-test and V-test

# faster version todo
# def stupid_mmd(x, y):
#     # x is list of point clouds
#     # y is list of point clouds
#     # pc size variable, len(x) and len(y) can be diff


def compute_mmd(x, y, kernel_func):
    """
    Args:
        x: shape [n_samples_1, n_points, 3]
        y: shape [n_samples_2, n_points, 3] 
        kernel_func: kernel function
    """
    n_x = len(x) 
    n_y = len(y) 
    
    
    xx_sum_tri = 0.0
    for i in range(n_x):
        for j in range(i+1, n_x):  
            xx_sum_tri += kernel_func(x[i], x[j])
    

    xx_sum_diag = 0.0
    for i in range(n_x):
        xx_sum_diag += kernel_func(x[i], x[i])
    
    xx_mean = (xx_sum_tri * 2 + xx_sum_diag) / (n_x * n_x)


    yy_sum_tri = 0.0
    for i in range(n_y):
        for j in range(i+1, n_y):
            yy_sum_tri += kernel_func(y[i], y[j])
    
    yy_sum_diag = 0.0
    for i in range(n_y):
        yy_sum_diag += kernel_func(y[i], y[i])
    
    yy_mean = (yy_sum_tri * 2 + yy_sum_diag) / (n_y * n_y)
    
   
    xy_sum = 0.0
    for i in range(n_x):
        for j in range(n_y):
            # print(x[i].shape, y[j].shape)
            xy_sum += kernel_func(x[i], y[j])
    xy_mean = xy_sum / (n_x * n_y)

    mmd = xx_mean + yy_mean - 2 * xy_mean

    return mmd

def stupid_kernel(A,B):
    # weak baseline perhaps / exhibiting importance of choosing kernel carefully

    # A is N x 3 point cloud
    # B is M x 3 point cloud

    meanA, meanB = torch.mean(A, 0), torch.mean(B, 0)
    covA = torch.einsum('nd,me->de', A, A) / len(A)
    covB = torch.einsum('nd,me->de', B, B) / len(B)

    embeddingA = torch.cat((meanA, covA.view(-1)))
    embeddingB = torch.cat((meanB, covB.view(-1)))

    # return torch.sum(embeddingA * embeddingB)
    dist = torch.norm(embeddingA - embeddingB)
    kernel_val = torch.exp(-1 * (dist**2) / 1000)
    return kernel_val

    # arbitrary distance between dumb descriptors!
    mn = torch.norm(meanA - meanB)
    cv = torch.norm(covA-covB, p='fro')

    # print(f'mn {mn} cv {cv}')
    dist = torch.exp((mn**2 + cv**2) / 10000)

    if dist < 0:
        breakpoint()

    return dist


def hausdorff_distance(A, B):
    """
    Compute the bidirectional Hausdorff distance between two point clouds A and B.
    
    Parameters:
        A (ndarray): First point cloud, shape (N, D).
        B (ndarray): Second point cloud, shape (M, D).

    Returns:
        float: The Hausdorff distance.
    """
    d_AB = directed_hausdorff(A, B)[0]  # A → B
    d_BA = directed_hausdorff(B, A)[0]  # B → A
    if d_AB <0 or d_BA < 0:
        breakpoint()
    return max(d_AB, d_BA)

def chamfer_kernel(x, y, sigma=1.0):
    """
    Args:
        x: shape [n_points, 3] 
        y: shape [n_points, 3] 
    """
    def chamfer_distance(p1, p2):
        p1_np = p1.detach().cpu().numpy()
        p2_np = p2.detach().cpu().numpy()
        
        tree1 = cKDTree(p1_np)
        tree2 = cKDTree(p2_np)
        
        dist1, _ = tree1.query(p2_np)
        dist2, _ = tree2.query(p1_np)
        
        mean_dist = (np.mean(dist1) + np.mean(dist2)) / 2.0
        
        return torch.tensor(mean_dist, device=p1.device)
    
    dist = chamfer_distance(x, y)
    return torch.exp(-dist / (2 * sigma * sigma))

def hausdorff_kernel(x, y, sigma=1.0):
    """
    Args:
        x: shape [n_points, 3] 
        y: shape [n_points, 3] 
    """
    def hausdorff_distance(p1, p2):
        p1_np = p1.detach().cpu().numpy()
        p2_np = p2.detach().cpu().numpy()
        
        tree1 = cKDTree(p1_np)
        tree2 = cKDTree(p2_np)
        
        dist1, _ = tree1.query(p2_np)
        dist2, _ = tree2.query(p1_np)
        
        h1 = np.max(dist1)
        h2 = np.max(dist2)
        max_dist = max(h1, h2)
        
        return torch.tensor(max_dist, device=p1.device)
    
    dist = hausdorff_distance(x, y)
    return torch.exp(-dist / (2 * sigma * sigma))

# #would take a long time to compute
# def emd_kernel(x, y, sigma=1.0):
#     def earth_mover_distance(p1, p2):
#         loss = SamplesLoss(loss="sinkhorn", p=2, blur=0.01)
#         return loss(p1, p2)
    
#     dist = earth_mover_distance(x, y)
#     return torch.exp(-dist / (2 * sigma * sigma))

# #would take a long time to compute
# def gromov_wasserstein_kernel(x, y, sigma=1.0):

#     def gromov_wasserstein_distance(p1, p2):
#         C1 = torch.cdist(p1, p1)
#         C2 = torch.cdist(p2, p2)
        
    
#         p = torch.ones(len(p1)) / len(p1)
#         q = torch.ones(len(p2)) / len(p2)
        
#         gw_dist = ot.gromov.gromov_wasserstein2(
#             C1.numpy(), C2.numpy(), 
#             p.numpy(), q.numpy(),
#             'square_loss', verbose=False
#         )
#         return torch.tensor(gw_dist)
    
    dist = gromov_wasserstein_distance(x, y)
    return torch.exp(-dist / (2 * sigma * sigma))
