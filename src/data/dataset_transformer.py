from typing import Dict, Any, List, Optional, Tuple
import glob
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from src.utils.utils import numpy_collate, set_data_directory

class TrnsfDataset(Dataset):
    """
    Dataset for trajectory transformer with file-level data organization.
    Ensures sequences come from the same source file.
    """

    def __init__(self, data_directory: str, sequence_length: int, selected_files: Optional[List[str]] = None):
        """
        Args:
            data_directory (str): Directory containing the .npz files.
            sequence_length (int): Length of sequences to create.
            selected_files (List[str], optional): List of specific file paths to use.
                                                If None, all files are used.
        """
        self.sequence_length = sequence_length
        
        # Get all data files, sorted for consistency
        all_data_files = sorted(glob.glob(str(Path(data_directory) / "**/*.npz"), recursive=True))
        
        if not all_data_files:
            raise FileNotFoundError(f"No .npz files found in {data_directory}")
        
        # Use selected files if provided
        if selected_files is not None:
            # Convert to absolute paths for comparison
            selected_files_abs = [str(Path(f).resolve()) for f in selected_files]
            data_files = [f for f in all_data_files if str(Path(f).resolve()) in selected_files_abs]
            if not data_files:
                raise ValueError("None of the selected files were found in the data directory")
        else:
            data_files = all_data_files

        # Process files and create sequence metadata (lazy loading approach)
        self.sequence_info = []  # List of (file_path, file_idx, start_idx) tuples
        self.file_data_cache = {}  # Cache for mmap'd file data
        
        for file_idx, file_path in enumerate(data_files):
            try:
                # Load with mmap for initial validation
                with np.load(file_path, mmap_mode='r') as loaded_data:
                    y_cyl = loaded_data['y_cyl']
                    latents = loaded_data['latents']
                    
                    # Validate data shapes
                    if len(y_cyl) != len(latents):
                        print(f"Warning: Skipping {file_path} - mismatched lengths")
                        continue
                    
                    if len(y_cyl) < sequence_length:
                        print(f"Warning: Skipping {file_path} - too short for sequence_length={sequence_length}")
                        continue
                    
                    # Store sequence metadata instead of actual data
                    num_sequences = len(y_cyl) - sequence_length + 1
                    for start_idx in range(num_sequences):
                        self.sequence_info.append((file_path, file_idx, start_idx))
                        
            except KeyError as e:
                print(f"Warning: Skipping {file_path} - missing key: {e}")
            except Exception as e:
                print(f"Error loading {file_path}: {e}")
        
        if not self.sequence_info:
            raise ValueError("No valid sequences found in the dataset")
        
        print(f"Dataset created: {len(self.sequence_info)} sequences from {len(set(info[1] for info in self.sequence_info))} files")

    def _get_file_data(self, file_path: str):
        """
        Get memory-mapped data for a file, using cache to avoid repeated loading.
        """
        if file_path not in self.file_data_cache:
            try:
                # Load with memory mapping for efficient access
                self.file_data_cache[file_path] = np.load(file_path, mmap_mode='r')
            except Exception as e:
                print(f"Error loading file {file_path} with mmap: {e}")
                # Fallback to regular loading
                self.file_data_cache[file_path] = np.load(file_path)
        
        return self.file_data_cache[file_path]

    def __len__(self) -> int:
        return len(self.sequence_info)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Load sequence data on-demand using memory mapping.
        """
        file_path, file_idx, start_idx = self.sequence_info[idx]
        
        # Get memory-mapped file data
        file_data = self._get_file_data(file_path)
        
        # Extract sequence
        end_idx = start_idx + self.sequence_length
        input_seq = file_data['y_cyl'][start_idx:end_idx].copy()  # .copy() to avoid mmap issues
        output_seq = file_data['latents'][start_idx:end_idx].copy()
        
        return input_seq, output_seq, file_idx

    def __del__(self):
        """
        Clean up memory-mapped files when dataset is destroyed.
        """
        for file_data in self.file_data_cache.values():
            if hasattr(file_data, 'close'):
                try:
                    file_data.close()
                except:
                    pass

def data_loader(loader_params: Dict[str, Any]):
    """
    Create DataLoader object(s) for the GPT dataset with pre-separated train/validation folders.

    Args:
        loader_params (Dict[str, Any]): Dictionary of loader parameters.
            Required: 'sequence_length', 'batch_size', 'shuffle', 'workers', 'root', 'mode'
            Optional: 'selected_labels'

    Returns:
        DataLoader or Tuple[DataLoader, DataLoader]: Single loader for test mode,
                                                    (train_loader, val_loader) for train mode
    """
    # Common DataLoader configuration
    loader_config = {
        'batch_size': loader_params['batch_size'],
        'drop_last': True,
        'num_workers': loader_params['workers'],
        'collate_fn': numpy_collate,
        'pin_memory': True,
    }
    
    # Add persistent_workers if we have workers
    if loader_params['workers'] > 0:
        loader_config['persistent_workers'] = True

    if loader_params['mode'] == 'train':
        print('# -- Creating train and validation datasets from separate folders')
        
        # Set up train and validation directories
        root_dir = Path(loader_params['root'])
        train_directory = root_dir / "train"
        val_directory = root_dir / "validation"
        
        print(f'- Train directory: {train_directory}')
        print(f'- Validation directory: {val_directory}')
        
        # Check if directories exist
        if not train_directory.exists():
            raise FileNotFoundError(f"Train directory not found: {train_directory}")
        if not val_directory.exists():
            raise FileNotFoundError(f"Validation directory not found: {val_directory}")
        
        # Get files from each directory
        train_files = sorted(glob.glob(str(train_directory / "**/*.npz"), recursive=True))
        val_files = sorted(glob.glob(str(val_directory / "**/*.npz"), recursive=True))
        
        if not train_files:
            raise FileNotFoundError(f"No .npz files found in train directory: {train_directory}")
        if not val_files:
            raise FileNotFoundError(f"No .npz files found in validation directory: {val_directory}")
        
        # Apply file selection if specified
        if 'selected_labels' in loader_params and loader_params['selected_labels'] is not None:
            selected_indices = loader_params['selected_labels']
            if max(selected_indices) >= len(train_files):
                raise ValueError(f"Selected index {max(selected_indices)} exceeds number of train files {len(train_files)}")
            train_files = [train_files[i] for i in selected_indices if i < len(train_files)]
            val_files = [val_files[i] for i in selected_indices if i < len(val_files)]
        
        print(f'- Training files: {len(train_files)}')
        print(f'- Validation files: {len(val_files)}')
        
        # Create separate datasets
        train_dataset = TrnsfDataset(
            data_directory=str(train_directory),
            sequence_length=loader_params['sequence_length'],
            selected_files=train_files
        )
        
        val_dataset = TrnsfDataset(
            data_directory=str(val_directory),
            sequence_length=loader_params['sequence_length'],
            selected_files=val_files
        )
        
        # Create loaders
        train_loader = DataLoader(train_dataset, shuffle=loader_params['shuffle'], **loader_config)
        val_loader = DataLoader(val_dataset, shuffle=False, **loader_config)  # Don't shuffle validation
        
        return train_loader, val_loader

    elif loader_params['mode'] == 'test':
        print('# -- Creating test dataset')
        
        # For test mode, use the original set_data_directory function
        data_directory = set_data_directory(loader_params['root'], loader_params['mode'])
        print(f'- Data directory: {data_directory}')
        
        # For test, optionally use selected files
        selected_files = None
        if 'selected_labels' in loader_params and loader_params['selected_labels'] is not None:
            all_data_files = sorted(glob.glob(str(Path(data_directory) / "**/*.npz"), recursive=True))
            selected_files = [all_data_files[i] for i in loader_params['selected_labels']]
        
        dataset = TrnsfDataset(
            data_directory=data_directory,
            sequence_length=loader_params['sequence_length'],
            selected_files=selected_files
        )
        
        test_loader = DataLoader(dataset, shuffle=False, **loader_config)  # Don't shuffle test
        return test_loader
    
    else:
        raise ValueError(f"Mode '{loader_params['mode']}' not recognized. Use 'train' or 'test'.")