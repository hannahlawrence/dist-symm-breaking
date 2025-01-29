import torch
import numpy as np
from datasets import *
from torch_geometric.loader import DataLoader
from scipy.spatial.distance import cdist
from geomloss import SamplesLoss
import ot
# from pytorch3d.ops import knn_points
from scipy.spatial import cKDTree
import utils

# 1, further accelerate the computation of mmd?
# 2, pytorch3d.ops.knn_points is not working? would this accelerate the computation of mmd?
# 3, mmd sometimes get negative even samples are 100, why? may be difference between U-test and V-test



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

    mmd = max(xx_mean + yy_mean - 2 * xy_mean, 0.0)

    
    return mmd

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



fixed_quaternions = torch.randn(130831, 4)
results = {}
kernels = {
    'chamfer': chamfer_kernel,
    'hausdorff': hausdorff_kernel
    # 'emd': emd_kernel,
    # 'gromov_wasserstein': gromov_wasserstein_kernel
}

N_samples = 2
qm9dir = 'data/qm9'
base_dataset = QM9(root=qm9dir)
rotation_operator = (lambda data, idx: utils.memoized_rotation(data, idx, fixed_quaternions))
transform_list_0 = [(rotation_operator, 0.1)]
dataset_0 = MetaAugmentedDataset(base_dataset, transform_list_0, label_operator=None)

transform_list_1 = [(rotation_operator, 0.1)]
dataset_1 = MetaAugmentedDataset(base_dataset, transform_list_1, label_operator=None)



loader_0 = DataLoader(dataset_0, batch_size=256, shuffle=False)
loader_1 = DataLoader(dataset_1, batch_size=256, shuffle=False)

point_clouds_1 = []  
point_clouds_2 = []  
for data_0, data_1 in zip(loader_0, loader_1):
    # print(data_0[0].pos.shape)
    # print(data_1[0].pos.shape)
    # pos_diff = data_0[0].pos - data_1[0].pos
    # if torch.any(pos_diff != 0):
    #     print("pos_diff contains non-zero elements.")
    # else:
    #     print("pos_diff contains only zero elements.")
    # print(pos_diff)
    point_clouds_1.append(data_0[0].pos)
    point_clouds_2.append(data_1[0].pos)
    if len(point_clouds_1) >= N_samples:  
        break
        



for kernel_name, kernel_func in kernels.items():
    mmd = compute_mmd(point_clouds_1, point_clouds_2, kernel_func)
    print(f'{kernel_name}: {mmd}')






    # # Example usage
    # for pc1, pc2 in zip(point_clouds_1, point_clouds_2):
    #     if detect_rotation_relation(pc1, pc2):
    #         print("Rotation relation detected between the point cloud samples.")
    #     else:
    #         print("No rotation relation detected between the point cloud samples.")

