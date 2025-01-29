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
from utils import rotate_molecule, generate_random_quaternion, canonicalize_molecule, generate_many_random_quaternions#, normalize_outputs, unnormalize_outputs
import copy

class RotatedQM9Dataset(QM9):
    def __init__(self, root, quaternions, split="train", apply_random_rot_frac=False, quat_ids=None):
        super().__init__(root)
        self.split = split

        #self.data, self.slices = self.processed_paths()
        self.apply_random_rot_frac = apply_random_rot_frac
        print('RANDOM ROT: ', self.apply_random_rot_frac)

        # generate random quaternions up here
        ds_len = super().__len__
        self.quaternions = quaternions 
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
    def __init__(self, root, split="train", transformed_class_balance=0.5, apply_random_rot_frac=0, canonicalize=False, trivial_test=False, fixed_transform=True, fixed_rotation=True, fixed_quaternions=None): #, quat_ids=None):
        
        # fixed_transform: fix which datapoints are from "transformed" dataset and which stay original
        # fixed_rotation: whenever a rotation happens, is it going to be the same rotation always for that datapoint, or drawn independently at each query time?

        super().__init__(root)
        self.split = split

        self.apply_random_rot_frac = apply_random_rot_frac
        print('RANDOM ROT: ', self.apply_random_rot_frac)

        self.transformed_class_balance = transformed_class_balance

        # generate random quaternions up here
        ds_len = super().__len__

        num_elts = ds_len()

        if fixed_transform:
            do_rotation = torch.rand(num_elts) < apply_random_rot_frac
            self.do_rotation = do_rotation
            transformed_mask = torch.rand(num_elts) < transformed_class_balance
            self.transformed_mask = transformed_mask
        else:
            self.transformed_mask = None
            self.do_rotation = None 
        if fixed_rotation and fixed_quaternions is None:
          fixed_quaternions = generate_many_random_quaternions(num_elts)

        self.fixed_quaternions = fixed_quaternions
        self.fixed_transform = fixed_transform 
        self.fixed_rotation = fixed_rotation 

        self.canonicalize = canonicalize # before doing anything, canonicalize the data

        self.trivial_test = trivial_test


    def __getitem__(self, idx, verbose=False):
        data = super().__getitem__(idx)

        if self.canonicalize:
            data = canonicalize_molecule(data)

        if self.fixed_transform:
            in_transformed_set = self.transformed_mask[idx]
            do_rotation = self.do_rotation[idx]
        else:
            in_transformed_set = (torch.rand(1) < self.transformed_class_balance)
            do_rotation = (torch.rand(1)) < self.apply_random_rot_frac

        if in_transformed_set:
            if do_rotation:
                if self.fixed_rotation:
                    rot_to_apply = self.fixed_quaternions[idx]
                else:
                    rot_to_apply = generate_random_quaternion()
                new_data = rotate_molecule(data, rot_to_apply)
                if self.trivial_test:
                    new_data.pos = 100*torch.ones(data.pos.shape).to(data.pos.device)
            label = 1
        else:
           new_data = data
           label = 0

        return new_data, label
    
class AugmentedQM9Dataset(QM9):
    def __init__(self, root, split="train", transformed_class_balance=0.5, apply_random_rot_frac=False, fixed_transform=True, fixed_rotation=True, fixed_quaternions=None): #, quat_ids=None):
        super().__init__(root)
        self.split = split

        self.apply_random_rot_frac = apply_random_rot_frac

        # generate random quaternions up here
        ds_len = super().__len__
        num_elts = ds_len()

        self.transformed_class_balance = transformed_class_balance
        self.fixed_rotation = fixed_rotation
        self.fixed_transform = fixed_transform
        self.fixed_quaternions = fixed_quaternions
        if fixed_rotation and self.fixed_quaternions is None:
           self.fixed_quaternions = generate_many_random_quaternions(ds_len())

        if self.fixed_transform:
            do_rotation = torch.rand(num_elts) < apply_random_rot_frac
            self.do_rotation = do_rotation

        self.means = self.data.y.mean(dim=0, keepdim=True)
        self.stds = self.data.y.std(dim=0, keepdim=True)

    def normalize(self, arr):
        return normalize_outputs(arr, means=self.means, stds=self.stds)

    def unnormalize(self, arr):
        return unnormalize_outputs(arr, means=self.means, stds=self.stds)

    def __getitem__(self, idx):
        data = super().__getitem__(idx)

        if self.fixed_transform:
            do_rotation = self.do_rotation[idx]
        else:
            do_rotation = (torch.rand(1)) < self.apply_random_rot_frac

        if do_rotation:
            if self.fixed_rotation:
                rot_to_apply = self.fixed_quaternions[idx]
            else:
                rot_to_apply = generate_random_quaternion()
            data = rotate_molecule(data, rot_to_apply)

        label = (data.y[0, 4:16] - self.means[0, 4:16]) / self.stds[0, 4:16]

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
            else:
                label = 0

            self.preprocessed_data.append((data, label))
        print('Dataset initialized!')

    def __getitem__(self, idx):
        return self.preprocessed_data[idx]

    def __len__(self):
        return len(self.preprocessed_data)
    
class AugmentedMD17Dataset(MD17):
    def __init__(self, root, split="train", molecule="aspirin", transformed_class_balance=0.5, apply_random_rot_frac=False, fixed_transform=True, fixed_rotation=True, fixed_quaternions=None):
        super().__init__(root, name=molecule)
        self.split = split
        self.molecule = molecule
        self.apply_random_rot_frac = apply_random_rot_frac

        # generate random quaternions up here
        ds_len = super().__len__
        num_elts = ds_len()

        self.transformed_class_balance = transformed_class_balance
        self.fixed_rotation = fixed_rotation
        self.fixed_transform = fixed_transform
        self.fixed_quaternions = fixed_quaternions
        if fixed_rotation and self.fixed_quaternions is None:
            self.fixed_quaternions = generate_many_random_quaternions(ds_len())

        if self.fixed_transform:
            do_rotation = torch.rand(num_elts) < apply_random_rot_frac
            self.do_rotation = do_rotation
        
        self.conversion = 0.043364  # convert to eV

        # Convert energy from kcal/mol to eV
        self.data.energy = self.data.energy #* self.conversion

        # Recompute means and stds after conversion to eV
        self.means = self.data.energy.mean(dim=0, keepdim=True)
        self.stds = self.data.energy.std(dim=0, keepdim=True)

        # compute force means
        self.force_means = self.data.force.mean(dim=0,keepdim=True)
        self.force_stds = self.data.force.std(dim=0, keepdim=True)
    def normalize(self, arr,value = "energy"):
        if value == "energy":
            return (arr - self.means) / self.stds
        else:
            return (arr - self.force_means) / self.force_stds

    def unnormalize(self, arr,value="energy"):
        if value == "energy":
            return (arr * self.stds) + self.means
        else:
            return (arr - self.force_means) / self.force_stds

    def __getitem__(self, idx):
        data = super().__getitem__(idx)

        if self.fixed_transform:
            do_rotation = self.do_rotation[idx]
        else:
            do_rotation = (torch.rand(1)) < self.apply_random_rot_frac

        if do_rotation:
            if self.fixed_rotation:
                rot_to_apply = self.fixed_quaternions[idx]
            else:
                rot_to_apply = generate_random_quaternion()
            data = rotate_molecule(data, rot_to_apply)

        # Normalize the energy label
        label = self.normalize(data.energy)#(data.energy - self.means) / self.stds
        forces = self.normalize(data.force,value="forces")
        return data, label, forces
