import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch_geometric.datasets import QM9, MD17
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool, MessagePassing
from torch_geometric.utils import add_self_loops, degree
import numpy as np
from scipy.spatial.transform import Rotation as R
from sklearn.model_selection import train_test_split
import time
from utils import rotate_molecule, generate_random_quaternion, canonicalize_molecule

class RotatedQM9Dataset(QM9):
    def __init__(self, root, quaternions, split="train", apply_random_rot_frac=False, quat_ids=None):
        super().__init__(root)
        self.split = split

        #self.data, self.slices = self.processed_paths()
        self.apply_random_rot_frac = apply_random_rot_frac
        print('RANDOM ROT: ', self.apply_random_rot_frac)

        # generate random quaternions up here
        ds_len = super().__len__
        self.quaternions = quaternions #giant_list_of_fixed_quaternions
        self.quat_ids = quat_ids


    def __getitem__(self, idx):
        data = super().__getitem__(idx)

        if self.apply_random_rot_frac > 0:
          if torch.rand(1)[0] < self.apply_random_rot_frac:
            data = rotate_molecule(data, generate_random_quaternion())

        quaternion = self.quaternions[idx] #generate_random_quaternion()
        rotated_data = rotate_molecule(data, quaternion)
        #print('quaternion shape at generation', quaternion.shape)
        rotated_data.quaternion = torch.tensor(quaternion, dtype=torch.float32).reshape(1,4)
        if self.quat_ids is not None:
          rotated_data.quat_id = self.quat_ids[idx]
          label = rotated_data.quat_id
        else:
          label = rotated_data.quaternion

        return rotated_data

class RotatedMD17Dataset(MD17):
    def __init__(self, root, quaternions, molecule = "aspirin", split="train", apply_random_rot_frac=False, quat_ids=None):
        super().__init__(root, name=molecule)
        self.split = split

        #self.data, self.slices = self.processed_paths()
        self.apply_random_rot_frac = apply_random_rot_frac
        print('RANDOM ROT: ', self.apply_random_rot_frac)

        # generate random quaternions up here
        ds_len = super().__len__
        self.quaternions = quaternions #giant_list_of_fixed_quaternions
        self.quat_ids = quat_ids


    def __getitem__(self, idx):
        data = super().__getitem__(idx)

        if self.apply_random_rot_frac > 0:
          if torch.rand(1)[0] < self.apply_random_rot_frac:
            data = rotate_molecule(data, generate_random_quaternion())

        quaternion = self.quaternions[idx] #generate_random_quaternion()
        rotated_data = rotate_molecule(data, quaternion)
        #print('quaternion shape at generation', quaternion.shape)
        rotated_data.quaternion = torch.tensor(quaternion, dtype=torch.float32).reshape(1,4)
        if self.quat_ids is not None:
          rotated_data.quat_id = self.quat_ids[idx]
          label = rotated_data.quat_id
        else:
          label = rotated_data.quaternion

        return rotated_data

class DetectRotatedQM9Dataset(QM9):
    def __init__(self, root, split="train", rotated_class_balance=0.5, apply_random_rot_frac=False, canonicalize=False): #, quat_ids=None):
        super().__init__(root)
        self.split = split

        self.apply_random_rot_frac = apply_random_rot_frac
        print('RANDOM ROT: ', self.apply_random_rot_frac)

        self.rotated_class_balance = rotated_class_balance

        # generate random quaternions up here
        ds_len = super().__len__

        self.canonicalize = canonicalize # before doing anything, canonicalize the data


    def __getitem__(self, idx):
        data = super().__getitem__(idx)

        if self.canonicalize:
          data = canonicalize_molecule(data)

        if torch.rand(1)[0] < self.rotated_class_balance: # "transformed" dataset is randomly rotated some fraction of the time
          if self.apply_random_rot_frac > 0 and torch.rand(1)[0] < self.apply_random_rot_frac:
            data = rotate_molecule(data, generate_random_quaternion())

            #data.pos = 100*torch.ones(data.pos.shape).to(data.pos.device)

          label = 1
        else:
          label = 0

        return data, label

class DetectRotatedMD17Dataset(MD17):
    def __init__(self, root, molecule="aspirin", split="train", rotated_class_balance=0.5, apply_random_rot_frac=False, canonicalize=False):
        super().__init__(root, name=molecule)
        self.split = split
        self.rotated_class_balance = rotated_class_balance
        self.apply_random_rot_frac = apply_random_rot_frac
        self.canonicalize = canonicalize

        # Precompute the dataset with rotations during initialization
        print('Initializing dataset...')
        self.preprocessed_data = []
        for idx in range(super().__len__()):
            data = super().__getitem__(idx)
            if self.canonicalize:
                data = canonicalize_molecule(data)

            if torch.rand(1)[0] < self.rotated_class_balance:
                if self.apply_random_rot_frac > 0 and torch.rand(1)[0] < self.apply_random_rot_frac:
                    data = rotate_molecule(data, generate_random_quaternion())
                label = 1
            else:
                label = 0

            self.preprocessed_data.append((data, label))
        print('Dataset initialized!')

    def __getitem__(self, idx):
        return self.preprocessed_data[idx]

    def __len__(self):
        return len(self.preprocessed_data)
