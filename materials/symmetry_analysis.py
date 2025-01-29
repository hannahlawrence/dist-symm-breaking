import torch
import numpy as np
from datasets import *
from torch_geometric.loader import DataLoader
from scipy.spatial.distance import cdist
from geomloss import SamplesLoss
import ot
# from pytorch3d.ops import knn_points
from scipy.spatial import cKDTree

def compute_mmd(x, y, kernel_func):
    """
    Args:
        x: shape [n_samples_1, n_points, 3]
        y: shape [n_samples_2, n_points, 3] 
        kernel_func: kernel function
    """
    n_x = len(x) 
    n_y = len(y) 
    
    
    xx_sum = 0.0
    for i in range(n_x):
        for j in range(i+1, n_x):  
            xx_sum += kernel_func(x[i], x[j])
    xx_mean = xx_sum / (n_x * (n_x-1) / 2 )  
    

    yy_sum = 0.0
    for i in range(n_y):
        for j in range(i+1, n_y):
            yy_sum += kernel_func(y[i], y[j])
    yy_mean = yy_sum / (n_y * (n_y-1) / 2 )
    
   
    xy_sum = 0.0
    for i in range(n_x):
        for j in range(n_y):
            # print(x[i].shape, y[j].shape)
            xy_sum += kernel_func(x[i], y[j])
    xy_mean = xy_sum / (n_x * n_y)
    
    return xx_mean + yy_mean - 2 * xy_mean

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

#would take a long time to compute
def emd_kernel(x, y, sigma=1.0):
    def earth_mover_distance(p1, p2):
        loss = SamplesLoss(loss="sinkhorn", p=2, blur=0.01)
        return loss(p1, p2)
    
    dist = earth_mover_distance(x, y)
    return torch.exp(-dist / (2 * sigma * sigma))

#would take a long time to compute
def gromov_wasserstein_kernel(x, y, sigma=1.0):

    def gromov_wasserstein_distance(p1, p2):
        C1 = torch.cdist(p1, p1)
        C2 = torch.cdist(p2, p2)
        
    
        p = torch.ones(len(p1)) / len(p1)
        q = torch.ones(len(p2)) / len(p2)
        
        gw_dist = ot.gromov.gromov_wasserstein2(
            C1.numpy(), C2.numpy(), 
            p.numpy(), q.numpy(),
            'square_loss', verbose=False
        )
        return torch.tensor(gw_dist)
    
    dist = gromov_wasserstein_distance(x, y)
    return torch.exp(-dist / (2 * sigma * sigma))



root_path = 'data/qm9'
quaternions = torch.randn(130831, 4)
results = {}
kernels = {
    'chamfer': chamfer_kernel,
    'hausdorff': hausdorff_kernel
    # 'emd': emd_kernel,
    # 'gromov_wasserstein': gromov_wasserstein_kernel
}
N_samples = 2

dataset_0 = RotatedQM9Dataset(
    root=root_path,
    quaternions=quaternions,
    apply_random_rot_frac=0.0
)
dataset_1 = RotatedQM9Dataset(
    root=root_path,
    quaternions=quaternions,
    apply_random_rot_frac=1.0
)

loader_0 = DataLoader(dataset_0, batch_size=256, shuffle=False)
loader_1 = DataLoader(dataset_1, batch_size=256, shuffle=False)

point_clouds_1 = []  
point_clouds_2 = []  
for data_0, data_1 in zip(loader_0, loader_1):
    point_clouds_1.append(data_0.pos)
    point_clouds_2.append(data_1.pos)
    if len(point_clouds_1) >= N_samples:  
        break
        



for kernel_name, kernel_func in kernels.items():
    mmd = compute_mmd(point_clouds_1, point_clouds_2, kernel_func)
    print(f'{kernel_name}: {mmd.item()}')




