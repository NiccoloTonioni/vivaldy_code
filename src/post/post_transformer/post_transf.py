# The script contains all the postprocessing funcitons used to visualize the results of the variational autoencoder architecture

# Author: Niccolò Tonioni 
# Institution: PPrime CNRS - University of Poitiers, France
# Code tested on: Python 3.10.12
# -- Data handling
import os
import json
# -- Flax 
from flax import linen as nn
from flax.training import train_state, checkpoints
# -- Jax
import jax 
# -- Numpy '
import numpy as np
# -- Optax
import optax
# -- Typing 
from typing import Any, Dict

################################################################################
#                                                                              #
#                               Inference Module                               #
#                                                                              #
################################################################################
class InferenceModule:
    """Inference module for gpt-like models
    Args:
        

    """

    def __init__(self,
                 model_class : nn.Module,
                 model_hparams : Dict[str, Any],
                 seed : int = 42,
                 logger_params : Dict[str, Any] = None,
                 init_signal : np.ndarray = None):
        super().__init__()

        self.model_class = model_class
        self.model_hparams = model_hparams
        self.model_code = f'nl_{model_hparams["n_layer"]}_nh_{model_hparams["n_head"]}_ne_{model_hparams["n_embd"]}_ps_{model_hparams["block_size"]}_dr_{model_hparams["dropout_rate"]}'
        
        self.seed = seed

        # Minimal config needed by init_logger's fallback branch
        self.config = {'model_class': model_class.__name__}

        # Create empty model. Note: no parameters yet
        self.model = self.model_class(**self.model_hparams)
        # Init trainer parts
        self.init_logger(logger_params)
        # Initialize model
        self.init_model(init_idx=init_signal)
        # # Print model summary
        # self.print_tabulate(init_idx=init_signal)

    def init_logger(self, logger_params):
        if logger_params is None:
            logger_params = dict()
        # Determine logging directory
        log_dir = logger_params.get('log_dir', None)
        if not log_dir:
            base_log_dir = logger_params.get('base_log_dir', 'checkpoints/')
            # Prepare logging
            log_dir = os.path.join(base_log_dir, self.config["model_class"])
            if 'logger_name' in logger_params:
                log_dir = os.path.join(log_dir, logger_params['logger_name'])
        # Prepare logging
        log_dir = os.path.join(log_dir, f'gpt_'+self.model_code)
        self.log_dir = log_dir

    def init_model(self, init_idx):
        # Initialize model
        self.rng = jax.random.PRNGKey(self.seed)
        self.rng, init_rng, dropout_init_rng = jax.random.split(self.rng, 3)
        params = self.model.init({'params': init_rng, 'dropout': dropout_init_rng}, init_idx, deterministic=False)['params']
        # Create default state. Optimizer is initialized later
        self.state = train_state.TrainState(step=0,
                                apply_fn=self.model.apply,
                                params=params,
                                tx=None,
                                opt_state=None)
    
    def print_tabulate(self,
                       init_idx : Any,):
        """
        Prints a summary of the Module represented as table.

        Args:
          init_idx: An input to the model with which the shapes are inferred.
        """
        print(self.model.tabulate(jax.random.PRNGKey(0), init_idx, deterministic=False))
         
    def save_metrics(self,
                   filename : str,
                   metrics : Dict[str, Any]):
      """
      Saves a dictionary of metrics to file. Can be used as a textual
      representation of the validation performance for checking in the terminal.

      Args:
        filename: Name of the metrics file without folders and postfix.
        metrics: A dictionary of metrics to save in the file.
      """
      file_path = os.path.join(self.log_dir, f'metrics/{filename}.json')

      # Check if the file exists
      if os.path.exists(file_path):
          with open(file_path, 'r') as f:
              # Load existing content
              existing_metrics = json.load(f)
      else:
          existing_metrics = {}

      # Add new metrics to existing metrics
      for key, value in metrics.items():
          if key not in existing_metrics:
              existing_metrics[key] = []
          existing_metrics[key].append(value)

      # Save the updated metrics to the file
      with open(file_path, 'w') as f:
          json.dump(existing_metrics, f, indent=4)

    def load_model(self, best:bool = False, verbose : bool = False):
        """
        Loads model parameters and batch statistics from the logging directory.
        """
        if not best:
            directory = os.path.join(self.log_dir, 'gpt_latest_'+self.model_code)
        else:
            directory = os.path.join(self.log_dir, 'gpt_best_'+self.model_code)
        # BUG: The ckpt_dir was incorrectly pointing to a subdirectory 'checkpoint'
        # FIX: Remove the extra '/checkpoint' from ckpt_dir
        # params = checkpoints.restore_checkpoint(ckpt_dir=os.path.join(directory, f'checkpoint'), target=self.state.params)
        params = checkpoints.restore_checkpoint(ckpt_dir=directory, target=self.state.params)
        if not params:
            raise ValueError(f'Could not load model from {directory}')
        if verbose:
            print(f'- Model loaded from {directory}')
        self.state = train_state.TrainState.create(apply_fn=self.model.apply,
                                                   params=params,
                                                   tx=self.state.tx if self.state.tx else optax.sgd(0.1))
        return self.state
    
    def bind_model(self):
        """
        Returns a model with parameters bound to it. Enables an easier inference
        access.

        Returns:
          The model with parameters and evt. batch statistics bound to it.
        """
        rng, dropout_rng = jax.random.split(self.rng)
        params = {'params': self.state.params}    
        return self.model.bind(params, rngs={'dropout': dropout_rng})    

################################################################################
#                                                                              #
#                               Helper Functions                               #
#                                                                              #
################################################################################
def initialize_inference_module(model_class, model_hparams, logger_params):
    """
    Initialize the trainer with the model and the hyperparameters
    Args:
        args (Namespace): arguments
    """

    # Init signal
    init_signal = np.zeros((8, model_hparams['block_size']), np.int32)

    # Create a trainer module with specified hyperparameters
    trainer = InferenceModule(model_class=model_class,
                            model_hparams=model_hparams,
                            init_signal=init_signal,
                            logger_params=logger_params)
    trainer.load_model(verbose=True, best=True)
    # -- Bind model
    trainer.model_bd = trainer.bind_model()
    return trainer

def get_reconstructions(trainer:InferenceModule, in_sgnl:np.array):
    """Get the latent trajectories from the cylinder signal
    Args:
        trainer (TrainerModule): trainer module
        in_sgnl (np.array): input signal
    """
    # -- Retrive latents
    in_sgnl = in_sgnl[None, :]
    out_ltnt  = jax.device_get(trainer.model_bd(in_sgnl))
    return out_ltnt[0]

def get_case_name_from_file(file:str):
    """Get the case name from the file
    Args:
        file (str): file name
    """
    basename = os.path.basename(file)
    case_name = basename.split('_')[-1].split('.')[0]
    return case_name


def inverse_min_max_scaling(scaled_value, feature_min, feature_max, feature_range=(0, 1)):
    """
    Inverses the MinMax scaling given the scaled value, original feature min, max, and feature range.

    Args:
        scaled_value (float or np.ndarray): The scaled value(s).
        feature_min (float): The min_ value from the MinMaxScaler fit.
        feature_max (float): The max_ value from the MinMaxScaler fit.
        feature_range (tuple, optional): The feature_range used in MinMaxScaler. Defaults to (0, 1).

    Returns:
        float or np.ndarray: The inversed scaled value(s), i.e., the original value(s).
    """
    min_range, max_range = feature_range

    # Handle the case where feature_max == feature_min to avoid division by zero
    if np.allclose(feature_max, feature_min):
        return feature_min  # or feature_max, as they are the same

    original_value = ((scaled_value - min_range) / (max_range - min_range)) * (feature_max - feature_min) + feature_min
    return original_value


def reshape_signal_to_batches_1d(signal_1d, batch_size):
    """
    Reshapes a 1D NumPy signal into batches of a specified size.

    Args:
        signal_1d (np.ndarray): The 1D input signal.
        batch_size (int): The desired size of each batch.

    Returns:
        np.ndarray: A 2D NumPy array (B, batch_size), where B is the
                    number of batches. The last batch might be smaller than
                    batch_size if the signal length is not perfectly divisible
                    by batch_size.
    """
    signal_size = signal_1d.size
    num_full_batches = signal_size // batch_size

    batches = np.zeros((num_full_batches, batch_size), dtype=signal_1d.dtype)
    # Extract full batches
    for i in range(num_full_batches):
        batches[i] = signal_1d[i * batch_size:(i+1) * batch_size]

    return batches # Convert list of batches to a NumPy array


def reshape_signal_to_batches_2d(signal_2d, batch_size):
    """
    Reshapes a 2D NumPy signal into *only full* batches of a specified size
    along the first dimension, discarding any remaining elements that
    don't form a full batch.

    Args:
        signal_2d (np.ndarray): The 2D input signal (shape: (signal_size, feature_dim)).
        batch_size (int): The desired size of each *full* batch along the first dimension.

    Returns:
        np.ndarray: A 3D NumPy array (B, batch_size, feature_dim), where B is the
                    number of *full* batches.  Any remaining elements that
                    don't form a full batch are discarded.
    """
    signal_size = signal_2d.shape[0]
    num_full_batches = signal_size // batch_size

    batches = np.zeros((num_full_batches, batch_size, signal_2d.shape[1]), dtype=signal_2d.dtype)
    # Extract ONLY full batches
    for i in range(num_full_batches):
        batches[i] = signal_2d[i * batch_size:(i+1) * batch_size, :]

    return np.array(batches)