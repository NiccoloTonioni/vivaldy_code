import argparse
# -- Data handling
import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'
# -- Config
import yaml
# -- Flax
import flax.linen as nn
# -- Models
from src.models.transformer.trajectory_transformer import TrajctoryTransformer
# -- Trainer
import src.trainers.transformer.trainer_transf as trainer
# -- JAX
import jax
from torch.utils.tensorboard import SummaryWriter

# Load central config
_cfg_path = os.environ.get("VIVALDY_CONFIG", "configs/run.yaml")
with open(_cfg_path) as _fh:
    _cfg = yaml.safe_load(_fh)

# Directory
working_directory = _cfg["paths"]["working_directory"]
os.chdir(working_directory)
checkpoints_path = os.path.join(
    working_directory,
    "pretrained_models", "checkpoints_transformer",
)

# Available Devices
import logging
logging.basicConfig(format="%(asctime)s  %(levelname)-8s  %(message)s", level=logging.INFO)
gpus = jax.devices('gpu')
logging.info("Available GPUs: %s", gpus)

# Arguments
parser = argparse.ArgumentParser(description='GPT Latent Space Model')
# -- Arguments for loading dataset
parser.add_argument('--loader_params',
                    type=dict,
                    default={'batch_size': _cfg['training']['batch_size'],
                             'root': _cfg['paths']['gpt_inputs_dir'],
                             'shuffle': True,
                             'mode': 'train',
                             'selected_labels': None,
                             'workers': 1},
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

parser.add_argument('--epochs',
                    type=int,
                    default=_cfg['training']['epochs_transformer'],
                    help='define number of epochs')
# Logger 
parser.add_argument('--logger_params',
                    type=dict,
                    default={'log_dir': checkpoints_path},
                    help='define logger directory')

parser.add_argument('--check_val_every_n_epoch',
                    type=int,
                    default=100,
                    help='define how often to check validation')
# Model
parser.add_argument('--model_class',
                    type=nn.Module,
                    default=TrajctoryTransformer, 
                    help='define model class to use')


parser.add_argument('--model_hparams',
                    type=dict,
                    default={'block_size': 64,
                             'n_embd': 36, #69,192,384 # should be divisible by the number of heads
                             'n_head': 3, #6
                             'n_layer': 3, #6
                             'dropout_rate': 0.2,
                             'use_bias': False},
                    help='define model parameters')

# Optimizer
parser.add_argument('--optimizer_hparams',
                    type=dict,
                    default={'optimizer': 'adam',
                             'learning_rate':  3e-4,
                             'learning_schedule': 'warmup_cosine_decay',
                             'warmup_steps': 1000,
                             'end_value' : 1e-4,
                             'gradient_clip': 1.0},
                    help='define optimizer hyperparameters')

# Postprocessing 
parser.add_argument('--save_reconstructions',
                    type=bool,
                    default=False,
                    help='define if save reconstructions')


# Debugging (turn off jitted functions)
parser.add_argument('--debug',
                    type=bool,
                    default=False,
                    help='define if debug mode is on')


args = parser.parse_args()

if __name__ == "__main__":  
    # Training
    if args.train:
        trainer.train_gpt(args)

    # test_path = "/home/ntonioni/Cylinder/Publication/src/data/gpt_inputs/test"
    # if args.save_reconstructions:
    #     trainer.save_generated_latents(args, test_path)