# This script contains all the utility functions used in the project.
# The functions are divided into the following categories:
# 1. Functions to convert from numpy/jax to torch and back
# 2. Functions to scale data

# Author: Niccolò Tonioni
# Institution: PPrime CNRS - University of Poitiers, France
# Code tested on: Python 3.10.12
# -- System I/O
import os
# -- Numpy
import numpy as np
# -- Jax
import jax
# -- Torch
import torch
import torchvision

################################################################################
#                                                                              #
#                                  Jax2Torch                                   #
#                                                                              #
################################################################################
def numpy_collate(batch):
    """Numpy version of default_collate for PyTorch"""
    if isinstance(batch[0], np.ndarray):
        return np.stack(batch)
    elif isinstance(batch[0], (tuple,list)):
        transposed = zip(*batch)
        return [numpy_collate(samples) for samples in transposed]
    else:
        return np.array(batch)

def jax_to_torch(imgs):
    """Map JAX or numpy tensors back to PyTorch"""
    imgs = jax.device_get(imgs)
    imgs = torch.from_numpy(imgs.astype(np.float32))
    imgs = imgs.permute(0, 3, 1, 2)
    return imgs

def apply_transforms(imgs, transform:torchvision.transforms):
    """Apply torch transformations to the images"""
    trasformed_imgs = []
    for img in imgs:
        img = torch.from_numpy(img)
        img = transform(img.permute(2,0,1))
        trasformed_imgs.append(img.permute(1,2,0).numpy())
    return np.array(trasformed_imgs)

################################################################################
#                                                                              #
#                              Scaling Functions                               #
#                                                                              #
################################################################################
def scale_tensor(tensor, min_val, max_val, range_scaling=[0, 1]):
    tensor -= min_val
    tensor /= (max_val - min_val)
    tensor *= (range_scaling[1] - range_scaling[0])
    tensor += range_scaling[0]
    return tensor

def inverse_scale_tensor(scaled_tensor, min_val, max_val, range_scaling=[0, 1]):
    scaled_tensor -= range_scaling[0]
    scaled_tensor /= (range_scaling[1] - range_scaling[0])
    scaled_tensor *= (max_val - min_val)
    scaled_tensor += min_val
    return scaled_tensor


################################################################################
#                                                                              #
#                              Set Data Directory                              #
#                                                                              #
################################################################################
def set_data_directory(root_dir:str, mode:str) -> str:
    """Set the data directory"""
    if mode == 'train' or mode =='validation':
        data_dir = os.path.join(root_dir, 'train')
    elif mode == 'test':
        data_dir = os.path.join(root_dir, 'test')
    else:
        raise ValueError('Mode not recognized')
    return data_dir

