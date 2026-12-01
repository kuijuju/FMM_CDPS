from pathlib import Path
import torch
import torchvision.transforms.functional as TF
import os
from torch.utils.data import Dataset, DataLoader
import random


PROJECT_DIR = Path(__file__).resolve().parents[1]


class DirectTensorTransform:
    def __call__(self, tensor):
        if random.random() < 0.4:
            tensor = TF.hflip(tensor)
        if random.random() < 0.4:
            tensor = TF.vflip(tensor)
        return tensor

class SeismicImpedanceDataset(Dataset):
    def __init__(self, imp_dir, indices, transform=None,imp_transform=None):
        self.imp_dir = imp_dir
        self.indices = indices
        self.transform = transform
        self.imp_transform = imp_transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        sample_idx = self.indices[idx]

        imp_path = os.path.join(self.imp_dir, f"{sample_idx}.pt")

        impedance = torch.load(imp_path).to(torch.float32)
        if impedance.dim() == 2:
            impedance = impedance.unsqueeze(0)
        if self.transform:
            impedance = self.transform(impedance)
        return impedance

def patch_loader_syn_inversion(per_val=1,bs=8):
    total_samples =256
    indices = list(range(total_samples))
    random.shuffle(indices)

    train_size = int(per_val * total_samples)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    # imp_dir = PROJECT_DIR / "data/synthetic_data_new/Univariate_TI/TI"
    imp_dir = "/work2/lzhou/fmm_project/synthetic_data_new/Univariate_TI/TI/" 
    train_transform = DirectTensorTransform()
    train_dataset = SeismicImpedanceDataset(
        imp_dir, train_indices, transform=train_transform,imp_transform=None)

    val_dataset = SeismicImpedanceDataset(
        imp_dir, val_indices, transform=None,imp_transform=None)
    train_loader = DataLoader(
        train_dataset,
        batch_size=bs,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    return train_loader,val_loader

class Test_SeismicImpedanceDataset(Dataset):
    def __init__(self, imp_dir, indices, transform=None,imp_transform=None):
        self.imp_dir = imp_dir
        self.indices = indices
        self.transform = transform
        self.imp_transform = imp_transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        sample_idx = self.indices[idx]+4500
        imp_path = os.path.join(self.imp_dir, f"{sample_idx}.pt")

        impedance = torch.load(imp_path).to(torch.float32)

        if impedance.dim() == 2:
            impedance = impedance.unsqueeze(0)
        if self.imp_transform:
            impedance = self.imp_transform(impedance)
        return impedance

def test_loader_syn_inversion(bs=1):
    total_samples =1
    test_indices = list(range(total_samples))
    # imp_dir = PROJECT_DIR / "data/synthetic_data_new/Univariate_TI/TI"
    imp_dir = "/work2/lzhou/fmm_project/synthetic_data_new/Univariate_TI/TI/" 
    test_dataset = Test_SeismicImpedanceDataset(
        imp_dir, test_indices, transform=None,imp_transform=None)
    test_loader = DataLoader(
        test_dataset,
        batch_size=bs,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    return test_dataset,test_loader
