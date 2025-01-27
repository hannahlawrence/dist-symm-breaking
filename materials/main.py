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
from models import MoleculeNetWithPositions, EquivariantMPNN, TransformerForQM9, CustomMLP
from datasets import RotatedQM9Dataset, DetectRotatedQM9Dataset, AugmentedQM9Dataset

from train import train_model

def main():

    # hydra for arguments

    


if __name__ == "__main__":
    main()