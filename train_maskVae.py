import argparse
# -- System
import os
# -- Config
import yaml
# -- Flax
import flax.linen as nn
# -- JAX
import jax
# -- Models
from src.models.autoencoder.mask_vae import mask_VAE
# -- Trainer
import src.trainers.autoencoder.trainer_vae as trainer
# -- Torch
from torchvision.transforms import v2
# -- Postprocessing
import src.post.post_autoencoder.post_vae as postprocessing

# Load central config
_cfg_path = os.environ.get("VIVALDY_CONFIG", "configs/run.yaml")
with open(_cfg_path) as _fh:
    _cfg = yaml.safe_load(_fh)

# Directory
working_directory = _cfg["paths"]["working_directory"]
os.chdir(working_directory)
checkpoints_path = os.path.join(working_directory, "pretrained_models/checkpoints_mask_vae/adam/")

# Available Devices
import logging
logging.basicConfig(format="%(asctime)s  %(levelname)-8s  %(message)s", level=logging.INFO)
gpus = jax.devices('gpu')
logging.info("Available GPUs: %s", gpus)

# Arguments
parser = argparse.ArgumentParser(description='AutoEncoder Cylinder')
# -- Arguments for loading dataset
parser.add_argument('--loader_params',
                    type=dict,
                    default={'batch_size': _cfg['training']['batch_size'],
                             'root': _cfg['paths']['flow_data_root'],
                             'frame' : 'fixed',
                             'shuffle': True,
                             'mode': 'train',
                             'transform': v2.CenterCrop(size=(_cfg['decoder']['crop_height'],
                                                              _cfg['decoder']['crop_width'])),
                             'workers': _cfg['training']['workers']},
                    help='define loader parameters')

# -- Arguments for trainer
parser.add_argument('--train',
                    type=bool,
                    default=False,
                    help='define if train model')

parser.add_argument('--trainer_params',
                    type=dict,
                    default={'load_checkpoint': False},
                    help='define trainer parameters')

# Logger 
parser.add_argument('--logger_params',
                    type=dict,
                    default={'log_dir': checkpoints_path},
                    help='define logger directory')

parser.add_argument('--check_val_every_n_epoch',
                    type=int,
                    default=20,
                    help='define how often to check validation')
# Model
parser.add_argument('--model_class',
                    type=nn.Module,
                    default=mask_VAE, 
                    help='define model class to use')

parser.add_argument('--model_hparams',
                    type=dict,
                    default={'filter_chn': 8, 
                             'latent_dim': 3, 
                             'activation_fn': 'silu'},
                    help='define model parameters')

# Optimizer
parser.add_argument('--optimizer_hparams',
                    type=dict,
                    default={'optimizer': 'adam',
                             'learning_rate':  0.002,
                             'learning_schedule': 'warmup_cosine_decay',
                             'warmup_steps': 100,
                             'end_value' : 1e-4,
                             'gradient_clip': 1.0},
                    help='define optimizer hyperparameters')

# parser.add_argument('--optimizer_hparams',
#                     type=dict,
#                     default={'optimizer': 'sgd',
#                              'learning_rate':  0.1,
#                              'nesterov': True,
#                              'learning_schedule': 'cosine_decay',
#                              'end_value' : 1e-4,
#                              'weight_decay': 1e-4,
#                              'gradient_clip': 1.0},
#                     help='define optimizer hyperparameters')


# Loss parameters
parser.add_argument('--beta_schedule',
                    type=str,
                    default='cyclic_linear',
                    help='define beta schedule to be used in KL divergence loss')

parser.add_argument('--beta_hparams',
                    type=dict,
                    default={'start_value': 0.0,
                             'end_value': 0.0001,
                             'n_cycles':2},  
                    help='define beta schedule parameters')

# Debugging (turn off jitted functions)
parser.add_argument('--debug',
                    type=bool,
                    default=False,
                    help='define if debug mode is on')
# Trainer
parser.add_argument('--epochs',
                    type=int,
                    default=1000,
                    help='define number of epochs')

# Postprocessing
parser.add_argument('--postprocess',
                    type=bool,
                    default=True,
                    help='define postprocessing parameters')
parser.add_argument('--post_hparams',
                    type=dict,
                    default={'load_best': True,
                             'case': '0556',},
                    help='define postprocessing parameters')


args = parser.parse_args()

if __name__ == "__main__":  
    if args.train:
        trainer.train_cylinder(args)

    # Postprocessing
    if args.postprocess:
        args.loader_params['mode'] = 'test'
        # postprocessing.check_random_reconstructions(args)
        # postprocessing.plot_case_reconstructions(args, im_index=[0,100])
        # postprocessing.plot_case_animation(args, frames=60)
        # postprocessing.save_reconstructions(args)
        # postprocessing.save_error_2_json(args)
        # postprocessing.save_latents(args)
        # postprocessing.save_latent_correlation_2_json(args)
        # postprocessing.plot_latent_space(args)
        postprocessing.plot_latent_space_animation(args)
