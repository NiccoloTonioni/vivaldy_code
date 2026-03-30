# The script contains all the postprocessing funcitons used to visualize the results of the variational autoencoder architecture

# Author: Niccolò Tonioni 
# Institution: PPrime CNRS - University of Poitiers, France
# Code tested on: Python 3.10.12
# -- Data functions
from src.data.dataset_autoencoder import data_loader
# -- Data handling
import os
import json
from copy import copy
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
    """Inference module for  for autoencoder"""

    def __init__(self,
                 model_class : nn.Module,
                 model_hparams : Dict[str, Any],
                 init_batch : Any,
                 seed : int = 42,
                 logger_params : Dict[str, Any] = None,
                 **kwargs):
        
        super().__init__()
        self.model_class = model_class
        self.model_hparams = model_hparams
    
        init_imgs, _, init_mask = init_batch
        self.init_imgs = init_imgs[:8]
        self.init_mask = init_mask[:8]
        
        self.seed = seed
        self.fixed_key = jax.random.PRNGKey(seed)

        # Minimal config needed by init_logger's fallback branch
        self.config = {'model_class': model_class.__name__}

        # Create empty model. Note: no parameters yet
        self.model = self.model_class(**self.model_hparams)
        # Init trainer parts
        self.init_logger(logger_params)
        # Initialize model
        self.init_model(self.init_imgs, self.init_mask)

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
        hparams = copy(self.model_hparams)
        latent_dim = hparams.pop('latent_dim')
        log_dir = os.path.join(log_dir, f'latent_space_{latent_dim}')
        self.log_dir = log_dir

    def init_model(self,
                   init_imgs : Any,
                   init_mask : Any):
        # Initialize model
        key = self.fixed_key
        self.key, init_rng = jax.random.split(key)
        params = self.model.init(init_rng, init_imgs, init_mask, self.fixed_key)['params']
        # Create default state. Optimizer is initialized later
        self.state = train_state.TrainState(step=0,
                                apply_fn=self.model.apply,
                                params=params,
                                tx=None,
                                opt_state=None)
        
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

    def load_model(self,  best:bool = False, verbose : bool = False):
        """
        Loads model parameters and batch statistics from the logging directory.
        """
        hparams = copy(self.model_hparams)
        latent_dim = hparams.pop('latent_dim')
        directory = self.log_dir 
        if not best:
            directory += f'/vae_latest_{latent_dim}'
        else:
            directory += f'/vae_best_{latent_dim}'
        params = checkpoints.restore_checkpoint(ckpt_dir=os.path.join(directory, f'checkpoint'), target=self.state.params)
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
        params = {'params': self.state.params}    
        return self.model.bind(params)
    

################################################################################
#                                                                              #
#                               Helper Functions                               #
#                                                                              #
################################################################################
# --------- Set Fixed Key ----------
# Key thatwillbe used for the stocatic variational model
seed = 0
fixed_key = jax.random.PRNGKey(seed)

def initialize_trainer(args, sample_batch:tuple):
    """
    Initialize the trainer with the model and the hyperparameters
    Args:
        args (Namespace): arguments
        sample_batch (tuple): sample batch to initialize the model
    """
    # Create a trainer module with specified hyperparameters
    trainer = InferenceModule(model_class=args.model_class,
                            model_hparams=args.model_hparams,
                            init_batch=sample_batch,
                            logger_params=args.logger_params)
    if args.post_hparams['load_best']:
        trainer.load_model(verbose=True, best=True)
    else:
        trainer.load_model(verbose=True)
    # -- Bind model
    trainer.model_bd = trainer.bind_model()
    return trainer

def get_reconstructions(trainer:InferenceModule, in_imgs:np.array, in_masks:np.array):
    """Get the reconstructed images
    Args:
        trainer (TrainerModule): trainer module
        in_imgs (np.array): input images
    """
    # -- Retrive latents
    imgs_recon, _, _  = jax.device_get(trainer.model_bd(in_imgs, in_masks, key=fixed_key))
    return imgs_recon

def get_case_name_from_file(file:str):
    """Get the case name from the file
    Args:
        file (str): file name
    """
    basename = os.path.basename(file)
    case_name = basename.split('_')[-1].split('.')[0]
    return case_name