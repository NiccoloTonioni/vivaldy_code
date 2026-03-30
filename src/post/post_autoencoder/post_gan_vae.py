# The script contains all the postprocessing funcitons used to visualize the results of the variational autoencoder architecture

# Author: Niccolò Tonioni 
# Institution: PPrime CNRS - University of Poitiers, France
# Code tested on: Python 3.10.12
# -- Data handling
import os
import json
from copy import copy
# -- Data functions
from src.data.dataset_autoencoder import data_loader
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
# -- Utils
from src.utils.utils import set_data_directory, apply_transforms, inverse_scale_tensor


################################################################################
#                                                                              #
#                               Inference Module                               #
#                                                                              #
################################################################################
class InferenceModule:
    """Inference module for adversarial variational autoencoder"""

    def __init__(self,
                 generator_class : nn.Module,
                 generator_hparams : Dict[str, Any],
                 init_batch : Any,
                 seed : int = 0,
                 logger_params : Dict[str, Any] = None):
        
        super().__init__()
        self.generator_class = generator_class
        self.generator_hparams = generator_hparams

        init_imgs, _, init_mask = init_batch
        self.init_imgs = init_imgs[:8]
        self.init_mask = init_mask[:8]

        self.seed = seed
        self.fixed_key = jax.random.PRNGKey(seed)

        # Minimal config needed by init_logger's fallback branch
        self.config = {'generator_class': generator_class.__name__}

        # Create empty model. Note: no parameters yet
        self.generator = self.generator_class(**self.generator_hparams)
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
            log_dir = os.path.join(base_log_dir, self.config["generator_class"])
            if 'logger_name' in logger_params:
                log_dir = os.path.join(log_dir, logger_params['logger_name'])
        # Prepare logging
        hparams = copy(self.generator_hparams)
        latent_dim = hparams.pop('latent_dim')
        log_dir = os.path.join(log_dir, f'mask_vae_gan_ld_{latent_dim}')
        self.log_dir = log_dir
        

    def init_model(self,
                   init_imgs : Any,
                   init_mask : Any):
        # Initialize model
        # Initialize model
        key = self.fixed_key
        self.key, generator_key  = jax.random.split(key, 2)
        params_gen = self.generator.init(generator_key, self.key, init_imgs, init_mask)['params']
        # Create default generator state. Optimizer is initialized later
        self.gen_state = train_state.TrainState(step=0,
                                apply_fn=self.generator.apply,
                                params=params_gen,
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

    def load_model(self, best:bool = False, verbose:bool = False):
        """
        Loads model parameters and batch statistics from the logging directory.
        """
        hparams = copy(self.generator_hparams)
        latent_dim = hparams.pop('latent_dim')
        filter_num = hparams.pop('filter_chn')
        directory = self.log_dir 
        if not best:
            directory_gen = directory + f'/generator_model_f{filter_num}_{latent_dim}'
        else:
            directory_gen = directory + f'/generator_best_f{filter_num}_{latent_dim}'
        gen_params = checkpoints.restore_checkpoint(ckpt_dir=os.path.join(directory_gen, f'checkpoint'), target=self.gen_state.params)
        if not gen_params:
            raise ValueError(f'Could not load generator from {directory_gen}')
        self.gen_state = train_state.TrainState.create(apply_fn=self.generator.apply,
                                                        params=gen_params,
                                                        # Optimizer will be overwritten when training starts
                                                        tx=self.gen_state.tx if self.gen_state.tx else optax.sgd(0.1))
        if verbose:
            print(f'- Model loaded from {directory_gen}')

        return self.gen_state
        
    def bind_model(self):
        """
        Returns a model with parameters bound to it. Enables an easier inference
        access.

        Returns:
          The model with parameters and evt. batch statistics bound to it.
        """
        params = {'params': self.gen_state.params}
        return self.generator.bind(params)
        

################################################################################
#                                                                              #
#                               Helper Functions                               #
#                                                                              #
################################################################################
# --------- Set Fixed Key ----------
# Key thatwillbe used for the stocatic variational model
seed = 0
fixed_key = jax.random.PRNGKey(seed)

def initialize_loader(args):
    """
    Initialize the trainer with the model and the hyperparameters
    """
    print('# - Loading data')
    # Create loaders
    if args.loader_params['shuffle']:
        print(' - Shuffling data')
    else:
        print(' - Not shuffling data')

    if args.loader_params['mode'] == 'train':
        print(" - using train loader")
        loader, _ = data_loader(loader_params=args.loader_params)
    elif args.loader_params['mode'] == 'validation':
        print(" - using validation loader")
        _, loader = data_loader(loader_params=args.loader_params)
    elif args.loader_params['mode'] == 'test':
        print(" - using test loader")
        loader = data_loader(loader_params=args.loader_params)
    else:
        raise ValueError("Mode not recognized")
    return loader

def initialize_inference_module(generator_class, generator_hparams, logger_params, sample_batch:tuple):
    """
    Initialize the trainer with the model and the hyperparameters
    Args:
        args (Namespace): arguments
        sample_batch (tuple): sample batch to initialize the model
    """
    # Create a trainer module with specified hyperparameters
    trainer = InferenceModule(generator_class=generator_class,
                            generator_hparams=generator_hparams,
                            init_batch=sample_batch,
                            logger_params=logger_params)
    trainer.load_model(verbose=True, best=True)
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
    imgs_recon, _, _  = jax.device_get(trainer.model_bd(fixed_key, in_imgs, in_masks))
    return imgs_recon

def get_case_name_from_file(file:str):
    """Get the case name from the file
    Args:
        file (str): file name
    """
    basename = os.path.basename(file)
    case_name = basename.split('_')[-1].split('.')[0]
    return case_name


def get_latents(trainer:InferenceModule, in_imgs:np.array, in_masks:np.array):
    """Get the latents
    Args:
        trainer (TrainerModule): trainer module
        in_imgs (np.array): input images
    """
    _, mean, logvar  = jax.device_get(trainer.model_bd(fixed_key, in_imgs, in_masks))
    mean = np.squeeze(mean)
    logvar = np.squeeze(logvar)
    return mean, logvar

################################################################################
#                                                                              #
#                             Save Model Outputs                               #
#                                                                              #
################################################################################
def save_reconstructions(args):
    """Save the reconstructions of the model
    Args:
        trainer (TrainerModule): trainer module
    """
    print('# - Saving reconstructions')
    # -- Initialize trainer
    loader = initialize_loader(args)
    trainer = initialize_inference_module(args.generator_class, 
                                        args.generator_hparams, 
                                        args.logger_params, 
                                        sample_batch=next(iter(loader)))
    # -- Get images for each case
    data_path = set_data_directory(args.loader_params['root'], args.loader_params['mode'], args.loader_params['frame'])
    data_files = [os.path.join(data_path, f) for f in os.listdir(data_path) if f.endswith('.npz')]
    data_files = sorted(data_files)
    for file in data_files:
        # - Load ground truth velocity and mask
        ground_truth = np.load(file)['velocities']
        ground_truth = apply_transforms(ground_truth, args.loader_params['transform'])
        mask = np.load(file)['mask']
        mask = apply_transforms(mask[...,None], args.loader_params['transform'])[...,0]
        # - Get reconstructions
        reconstructions = []
        batch_size = 20
        for i in range(0, ground_truth.shape[0], batch_size):
            imgs_recon = get_reconstructions(trainer, ground_truth[i:i+batch_size], mask[i:i+batch_size])
            reconstructions.append(imgs_recon)
        reconstruction = np.concatenate(reconstructions, axis=0)
        # - Inverse scale
        scale_values = np.load(file)['norm_values']  #[min_u, min_v, max_u, max_v]
        ground_truth = inverse_scale_tensor(ground_truth, scale_values[:1], scale_values[1:], range_scaling=[0, 1])
        reconstruction = inverse_scale_tensor(reconstruction, scale_values[:1], scale_values[1:], range_scaling=[0, 1])
        # - Save
        case_name = get_case_name_from_file(file)
        save_dir = trainer.log_dir + f'/reconstructions'
        os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(os.path.join(save_dir, f'reconstructions_{case_name}.npz'), 
                            ground_truth=ground_truth, 
                            reconstruction=reconstruction,
                            mask=mask)
        print(f'# - Saved case {case_name} in {save_dir}')

def save_latents(args):
    """Save the latents of the model
    Args:
        trainer (TrainerModule): trainer module
    """
    print('# - Saving latents')
    # -- Initialize trainer
    loader = initialize_loader(args)
    trainer = initialize_inference_module(args.generator_class, 
                                        args.generator_hparams, 
                                        args.logger_params, 
                                        sample_batch=next(iter(loader)))
    # -- Get images for each case
    data_path = set_data_directory(args.loader_params['root'], args.loader_params['mode'])
    data_files = [os.path.join(data_path, f) for f in os.listdir(data_path) if f.endswith('.npz')]
    data_files = sorted(data_files)
    print(f'# - Found {len(data_files)} data files in {data_path}')
    for file in data_files:
        # - Load ground truth velocity and mask
        ground_truth = np.load(file)['velocities']
        ground_truth = apply_transforms(ground_truth, args.loader_params['transform'])
        mask = np.load(file)['mask']
        mask = apply_transforms(mask[...,None], args.loader_params['transform'])[...,0]
        # - Get latents
        latents = []
        batch_size = 20
        for i in range(0, ground_truth.shape[0], batch_size):
            lat_mean, _ = get_latents(trainer, ground_truth[i:i+batch_size], mask[i:i+batch_size])
            latents.append(lat_mean)
        latents = np.concatenate(latents, axis=0)
        print(f'# - Found {latents.shape[0]} latents for case {get_case_name_from_file(file)}')
        # - Save
        case_name = get_case_name_from_file(file)
        save_dir = trainer.log_dir + f'/latents'
        cyl_displ = np.load(file)['cyl_displ']
        os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(os.path.join(save_dir, f'latents_{case_name}.npz'), 
                            latents=latents, cyl_displ=cyl_displ)
        print(f'# - Saved case {case_name} in {save_dir}')