from pathlib import Path
import torch
import torchvision.transforms.functional as TF
import os
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler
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


class DistributedEvalSampler(Sampler):
    """Shard evaluation data across ranks without padding or duplication."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.rank = torch.distributed.get_rank()
        self.world_size = torch.distributed.get_world_size()

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self):
        remaining = len(self.dataset) - self.rank
        return max(0, (remaining + self.world_size - 1) // self.world_size)

    def set_epoch(self, epoch):
        # Kept for the same interface as DistributedSampler. Evaluation order is
        # intentionally fixed.
        return None

def patch_loader_syn_inversion(per_val=1, bs=8, split_seed=2019,
                               return_train_eval=False):
    total_samples = 4500
    indices = list(range(total_samples))
    # Every DDP rank must build exactly the same split.  Using the process-wide
    # RNG here used to make the split depend on ``local_rank`` and leaked
    # validation samples into another rank's training set.
    split_rng = random.Random(split_seed)
    split_rng.shuffle(indices)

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
    # A transform-free view of the training split is used to compute a frozen
    # end-of-epoch objective that is directly comparable with validation.
    train_eval_dataset = SeismicImpedanceDataset(
        imp_dir, train_indices, transform=None, imp_transform=None)
    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    val_sampler = DistributedEvalSampler(val_dataset)
    train_eval_sampler = DistributedEvalSampler(train_eval_dataset)
    train_loader = DataLoader(
        train_dataset,
        batch_size=bs,
        sampler=train_sampler,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=bs,
        sampler=val_sampler,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    train_eval_loader = DataLoader(
        train_eval_dataset,
        batch_size=bs,
        sampler=train_eval_sampler,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    if return_train_eval:
        return (train_loader, train_eval_loader, val_loader,
                train_sampler, train_eval_sampler, val_sampler)
    return train_loader,val_loader,train_sampler, val_sampler
