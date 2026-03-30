# The script contains the definition of the dataset calss and the dataloader.
from typing import Dict, Any
# -- Directories search 
import os
import glob
# -- Numpy
import numpy as np
# -- Torch dataset
import torch
from torch.utils.data import Dataset, DataLoader
from src.utils.utils import numpy_collate, set_data_directory


class CylinderVivDataset(Dataset):
    def __init__(self, data_directory, transform=None, mode='train', selected_labels=None):
        """ Vortex induced vibrations cylinder dataset from "Pprime Maggie database".
        Args:
            data_directory  (str) : directory containing the PIV images.
            transform (torchvision.transforms) : transform to apply to the data 
            mode      (str) : 'train', 'validation' or 'test' mode.  
                               - 'train' : first 900 snapshots of each case
                               - 'validation' : last 100 snapshots of each case
                               - 'test' : all snapshots of each case
            selected_labels (list or None) : list of labels to include. If None, all labels are used.
        """
        data = []
        labels = []
        masks = []
        
        data_files = sorted(glob.glob(data_directory + "**/*.npz", recursive=True))

        for i, file in enumerate(data_files):
            loaded_data = np.load(file)
            if mode == 'train':
                velocities = loaded_data['velocities'][:900]
                mask = loaded_data['mask'][:900]
            elif mode == 'validation':
                velocities = loaded_data['velocities'][900:]
                mask = loaded_data['mask'][900:]
            elif mode == 'test':
                velocities = loaded_data['velocities']
                mask = loaded_data['mask']
            else:
                raise ValueError(f"Invalid mode: {mode}")

            num_samples = velocities.shape[0]
            data.append(velocities)
            masks.append(mask)
            labels.extend([i] * num_samples)

        # Convert to numpy arrays
        self._data = torch.from_numpy(np.concatenate(data, axis=0))
        self._labels = np.array(labels)
        self._mask = torch.from_numpy(np.concatenate(masks, axis=0))
        self._transform = transform

        # Apply label filtering if selected_labels is provided
        if selected_labels is not None:
            mask = np.isin(self._labels, selected_labels)
            self._data = self._data[mask]
            self._labels = self._labels[mask]
            self._mask = self._mask[mask]

    def __len__(self):
        return self._data.shape[0]

    def __getitem__(self, idx):
        image = self._data[idx]
        label = self._labels[idx]
        mask = self._mask[idx]

        if self._transform:
            image = self._transform(image.permute(2, 0, 1))  # (C,H,W)
            image = image.permute(1, 2, 0)  # (H,W,C)
            mask = self._transform(mask[..., None].permute(2, 0, 1))  # (C,H,W)
            mask = mask.permute(1, 2, 0)  # (H,W,C)

        return image.numpy(), label, mask[..., 0].numpy()  # Remove channel dimension from mask
    
def data_loader(loader_params: Dict[str, Any]):
    shuffle = loader_params['shuffle']
    workers = loader_params['workers']
    data_dir = set_data_directory(loader_params['root'], loader_params['mode'])
    print(f'- Data directory: {data_dir}')
    selected_labels = loader_params.get('selected_labels', None)
    if selected_labels is None:
        if loader_params['mode']=='train' or loader_params['mode']=='validation':
            print('# -- Loading train and validation dataset')
            train_set = CylinderVivDataset(data_directory=data_dir, transform=loader_params['transform'], mode='train')
            validation_set = CylinderVivDataset(data_directory=data_dir, transform=loader_params['transform'], mode='validation')
            train_loader = DataLoader(train_set, 
                                      batch_size=loader_params['batch_size'], 
                                      drop_last=True, 
                                      shuffle=shuffle, 
                                      pin_memory=True, 
                                      num_workers=workers, 
                                      collate_fn=numpy_collate, 
                                      persistent_workers=True)
            validation_loader = DataLoader(validation_set, 
                                           batch_size=loader_params['batch_size'], 
                                           drop_last=True, 
                                           shuffle=shuffle, 
                                           num_workers=workers, 
                                           collate_fn=numpy_collate) 
            del train_set, validation_set
            return train_loader, validation_loader

        if loader_params['mode']=='test':
            print('# -- Loading test dataset')
            test_set = CylinderVivDataset(data_directory=data_dir, transform=loader_params['transform'], mode='test')
            test_loader = DataLoader(test_set, 
                                     batch_size=loader_params['batch_size'], 
                                     drop_last=True, 
                                     shuffle=shuffle, 
                                     pin_memory=True, 
                                     num_workers=workers, 
                                     collate_fn=numpy_collate)
            del test_set
            return test_loader
    else:
        print(f'- Using subset of cases with labels: {selected_labels}')
        if loader_params['mode']=='train' or loader_params['mode']=='validation':
            print('# -- Loading train and validation dataset')
            train_set = CylinderVivDataset(data_directory=data_dir, transform=loader_params['transform'], mode='train', selected_labels=selected_labels)
            validation_set = CylinderVivDataset(data_directory=data_dir, transform=loader_params['transform'], mode='validation', selected_labels=selected_labels)
            train_loader = DataLoader(train_set, 
                                      batch_size=loader_params['batch_size'], 
                                      drop_last=True, 
                                      shuffle=shuffle, 
                                      pin_memory=True, 
                                      num_workers=workers, 
                                      collate_fn=numpy_collate, 
                                      persistent_workers=True)
            validation_loader = DataLoader(validation_set, 
                                           batch_size=loader_params['batch_size'], 
                                           drop_last=True, 
                                           shuffle=shuffle, 
                                           num_workers=workers, 
                                           collate_fn=numpy_collate) 
            del train_set, validation_set
            return train_loader, validation_loader

        if loader_params['mode']=='test':
            print('# -- Loading test dataset')
            test_set = CylinderVivDataset(data_directory=data_dir, transform=loader_params['transform'], mode='test', selected_labels=selected_labels)
            test_loader = DataLoader(test_set, 
                                     batch_size=loader_params['batch_size'], 
                                     drop_last=True, 
                                     shuffle=shuffle, 
                                     pin_memory=True, 
                                     num_workers=workers, 
                                     collate_fn=numpy_collate)
            del test_set
            return test_loader