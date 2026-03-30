import os 
import json
import numpy as np
from copy import copy
from typing import Any, Tuple, Iterator, Dict, Callable
# -- JAX
import jax
# -- Flax 
from flax import linen as nn
from flax.training import train_state, checkpoints
# -- Optax (Optimizers in JAX)
import optax
# -- Time
import time
# -- Torchvision
import torchvision
# -- Utils
from src.utils.utils import jax_to_torch, scale_tensor
# -- Summary Writer
from torch.utils.tensorboard import SummaryWriter
# -- Data functions
from src.data.dataset_autoencoder import data_loader

class GenerateCallback:
    """Callback to generate and log reconstructions during training
    Args:
        input_imgs (np.ndarray): Images to reconstruct during training
        every_n_epochs (int): Only save those images every N epochs (otherwise tensorboard gets quite large)"""

    def __init__(self, fixed_key, input_imgs, input_mask, every_n_epochs=100):
        super().__init__()
        self.input_imgs = input_imgs  # Images to reconstruct during training
        self.input_mask = input_mask  # Mask used during training
        self.every_n_epochs = every_n_epochs  # Only save those images every N epochs (otherwise tensorboard gets quite large)
        self.fixed_key = fixed_key

    def log_generations(self, model, state, logger, epoch):
        if epoch % self.every_n_epochs == 0:
            reconst_imgs = model.apply({'params': state.params}, self.fixed_key, self.input_imgs, self.input_mask)[0]
            reconst_imgs = jax.device_get(reconst_imgs* self.input_mask[...,None])
            rcnst_imgs_scaled = scale_tensor(reconst_imgs, target_range=[0, 1])
            in_imgs = jax.device_get(self.input_imgs * self.input_mask[...,None])
            in_imgs_scaled = scale_tensor(in_imgs, target_range=[0, 1])
            # Plot and add to tensorboard
            imgs = np.stack([in_imgs_scaled, rcnst_imgs_scaled], axis=1).reshape(-1, *self.input_imgs.shape[1:]) # Stack in axis 1. Then flatten axis 0 and 1
            imgs = jax_to_torch(imgs)
            grid = torchvision.utils.make_grid(imgs, nrow=2, normalize=True, value_range=(0,1))
            logger.add_image("Reconstructions", grid, global_step=epoch)
            logger.add_image("Reconstructions u", grid[0], global_step=epoch, dataformats='HW')
            logger.add_image("Reconstructions v", grid[1], global_step=epoch, dataformats='HW')

class betaLinearScheduler:
    """Beta schedule, linear growth to max value
    Args:
        start_value (float): initial value of beta
        end_value (float): final value of beta
        warmup (int): number of epochs to reach final value"""

    def __init__(self, start_value, end_value, warmup):
        self.start_value = start_value
        self.end_value = end_value
        self.warmup = warmup

    def getBeta(self, epoch, prints=False):

        if epoch < self.warmup:
            beta = self.start_value + (self.end_value - self.start_value) * epoch / self.warmup
            if prints:
                print(beta)
            return beta
        else:
            return self.end_value
        
class betaCyclicLinearScheduler:
    """Beta schedule, with cyclic linear growth to max value
    Args:
        start_value (float): initial value of beta
        end_value (float): final value of beta
        n_epochs (int): number of training epochs
        n_cycles (int): number of restart cycles 
        ratio (float): ratio of the cycle iterations where beta is increasing"""

    def __init__(self, start_value, end_value, n_epochs, n_cycles, ratio=0.5):
        schedule = np.ones(n_epochs) * end_value
        period = n_epochs/n_cycles
        step = (end_value-start_value)/(period*ratio) # linear schedule

        for c in range(n_cycles):

            v , i = start_value , 0
            while v <= end_value and (int(i+c*period) < n_epochs):
                schedule[int(i+c*period)] = v
                v += step
                i += 1

        self.schedule = schedule

    def getBeta(self, epoch, prints=False):
        beta = self.schedule[epoch]
        return beta

class TrainerModule:
    """Trainer module for adversarial variational autoencoder
    Args:
        filter_chn (int): number of filters in the first convolutional layer
        latent_dim (int): dimensionality of the latent space
        model      (nn.Module): autoencoder model 

        learning_rate    (float): learning rate for the optimizer
        seed             (int): random seed for reproducibility
        checkpoints_path (str): path to save checkpoints

        trainer_loader    (torch.utils.data.DataLoader): data loader for training set
        validation_loader (torch.utils.data.DataLoader): data loader for validation set

    """

    def __init__(self,
                 generator_class : nn.Module,
                 generator_hparams : Dict[str, Any],
                 discriminator_class : nn.Module,
                 discriminator_hparams : Dict[str, Any],
                 optimizer_hparams_generator : Dict[str, Any],
                 optimizer_hparams_discriminator : Dict[str, Any],
                 loss_params : Dict[str, Any],
                 init_batch : Any,
                 seed : int = 42,
                 logger_params : Dict[str, Any] = None,
                 debug : bool = False,
                 check_val_every_n_epoch : int = 1,
                 **kwargs):
        
        super().__init__()
        self.generator_class = generator_class
        self.generator_hparams = generator_hparams

        self.discriminator_class = discriminator_class
        self.discriminator_hparams = discriminator_hparams

        self.optimizer_hparams_generator = optimizer_hparams_generator
        self.optimizer_hparams_discriminator = optimizer_hparams_discriminator
        self.loss_params = loss_params
        
        init_imgs, _, init_mask = init_batch
        self.init_imgs = init_imgs[:8]
        self.init_mask = init_mask[:8]

        self.seed = seed
        self.fixed_key = jax.random.PRNGKey(seed)

        self.check_val_every_n_epoch = check_val_every_n_epoch
        self.debug = debug
        
        # Set of hyperparameters to save
        self.config = {
            'generator_class': generator_class.__name__,
            'generator_hparams': generator_hparams,
            'optimizer_hparams_generator': optimizer_hparams_generator,
            'discriminator_class': discriminator_class.__name__,
            'discriminator_hparams': discriminator_hparams,
            'optimizer_hparams_discriminator': optimizer_hparams_discriminator,
            'logger_params': logger_params,
            'loss_params': loss_params,
            'check_val_every_n_epoch': check_val_every_n_epoch,
            'seed': self.seed
        }
        self.config.update(kwargs)
        # Create empty model. Note: no parameters yet
        self.generator = self.generator_class(**self.generator_hparams)
        self.discriminator = self.discriminator_class(**self.discriminator_hparams)
        # Init trainer parts
        self.init_logger(logger_params)
        # Create jitted training and eval functions
        self.create_jitted_functions()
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
        self.generate_callback = GenerateCallback(self.fixed_key, self.init_imgs, self.init_mask, every_n_epochs=self.check_val_every_n_epoch)
        self.logger_training = SummaryWriter(log_dir=self.log_dir+"/training")
        self.logger_recon_train = SummaryWriter(log_dir=self.log_dir+"/recon_training")
        self.logger_kl_train = SummaryWriter(log_dir=self.log_dir+"/kl_training")
        self.logger_adv_train = SummaryWriter(log_dir=self.log_dir+"/adv_training")
        self.logger_validation = SummaryWriter(log_dir=self.log_dir+"/validation")
        self.logger_recon_val = SummaryWriter(log_dir=self.log_dir+"/recon_validation")
        self.logger_kl_val = SummaryWriter(log_dir=self.log_dir+"/kl_validation")
        self.logger_adv_val = SummaryWriter(log_dir=self.log_dir+"/adv_validation")
        if not os.path.isfile(os.path.join(log_dir, 'hparams.json')):
            os.makedirs(os.path.join(log_dir, 'metrics/'), exist_ok=True)
            with open(os.path.join(log_dir, 'hparams.json'), 'w') as f:
                json.dump(self.config, f, indent=4)

    def init_model(self,
                   init_imgs : Any,
                   init_mask : Any):
        # Initialize model
        # Initialize model
        key = self.fixed_key
        self.key, generator_key, discriminator_key  = jax.random.split(key, 3)
        params_gen = self.generator.init(generator_key, self.key, init_imgs, init_mask)['params']
        # Create default generator state. Optimizer is initialized later
        self.gen_state = train_state.TrainState(step=0,
                                apply_fn=self.generator.apply,
                                params=params_gen,
                                tx=None,
                                opt_state=None)
        # Create default variables for discriminator state. Optimizer and state are initialized later for batch stats
        params_dis = self.discriminator.init(discriminator_key, init_imgs, init_mask)['params']
        self.disc_state = train_state.TrainState(step=0,
                                                apply_fn=self.discriminator.apply,
                                                params=params_dis,
                                                tx=None,
                                                opt_state=None)

    def print_tabulate(self,
                       exmp_input : Any, 
                       exmp_mask : Any):
        """
        Prints a summary of the Module represented as table.

        Args:
          exmp_input: An input to the model with which the shapes are inferred.
        """
        print(self.generator.tabulate(jax.random.PRNGKey(0), self.key, exmp_input, exmp_mask))
        print(self.discriminator.tabulate(jax.random.PRNGKey(0), exmp_input, exmp_mask))
    
    def init_optimizer(self,
                       num_epochs : int,
                       num_steps_per_epoch : int,
                       mode : str,):
        """
        Initializes the optimizer and learning rate scheduler.

        Args:
          hparams: Hyperparameters for the optimizer.
          num_epochs: Number of epochs the model will be trained for.
          num_steps_per_epoch: Number of training steps per epoch.
        """
        if mode == 'generator':
            hparams = copy(self.optimizer_hparams_generator)
        elif mode == 'discriminator':
            hparams = copy(self.optimizer_hparams_discriminator)
        else:
            assert False, f'Unknown mode "{mode}", it can only be "generator" or "discriminator"'

        # Initialize optimizer
        optimizer_name = hparams.pop('optimizer', 'adamw')
        if optimizer_name.lower() == 'adam':
            opt_class = optax.adam
        elif optimizer_name.lower() == 'adamw':
            opt_class = optax.adamw
        elif optimizer_name.lower() == 'sgd':
            opt_class = optax.sgd
        else:
            assert False, f'Unknown optimizer "{opt_class}"'
        # Initialize learning rate scheduler
        lr = hparams.pop('learning_rate', 1e-3)
        
        learning_schedule = hparams.pop('learning_schedule', 'linear')
        if learning_schedule == 'linear':
            lr_schedule = optax.piecewise_constant_schedule(
                init_value=lr,
                boundaries_and_scales={int(num_steps_per_epoch*num_epochs*0.3): 0.1,
                                       int(num_steps_per_epoch*num_epochs*0.6): 0.1,
                                       int(num_steps_per_epoch*num_epochs*0.85): 0.1})
        elif learning_schedule == 'warmup_cosine_decay':
            init_value = hparams.pop('init_value', 0.0)
            warmup_steps = hparams.pop('warmup_steps', 500)
            end_value_scale = hparams.pop('end_value', 1e-2)
            lr_schedule = optax.warmup_cosine_decay_schedule(
                init_value=init_value,
                peak_value=lr,
                warmup_steps=warmup_steps,
                decay_steps=num_steps_per_epoch*num_epochs,
                end_value=lr*end_value_scale
                )
        elif learning_schedule == 'cosine_decay':
            end_value_scale = hparams.pop('end_value', 1e-2)
            lr_schedule = optax.cosine_decay_schedule(
                init_value=lr,
                decay_steps=num_steps_per_epoch*num_epochs,
                alpha=lr*end_value_scale)
        else:
            assert False, f'Unknown learning schedule "{learning_schedule}"'

        # Clip gradients at max value, and evt. apply weight decay
        transf = [optax.clip_by_global_norm(hparams.pop('gradient_clip', 1.0))]
        if opt_class == optax.sgd and 'weight_decay' in hparams:  # wd is integrated in adamw
            transf.append(optax.add_decayed_weights(hparams.pop('weight_decay', 0.0)))
        optimizer = optax.chain(
            *transf,
            opt_class(lr_schedule, **hparams)
        )
        return optimizer 
    
    def initialize_train_states(self,
                                num_epochs : int,
                                num_steps_per_epoch : int):
        """
        Initializes the generator and discriminator train states.
        """
        # Initialize optimizer generator 
        optimizer_gen = self.init_optimizer(num_epochs=num_epochs,
                                            num_steps_per_epoch=num_steps_per_epoch,
                                            mode='generator')
        self.gen_state = train_state.TrainState.create(apply_fn=self.gen_state.apply_fn,
                                       params=self.gen_state.params,
                                       tx=optimizer_gen)
        
        # Initialize schedule for beta generatore loss
        beta_schedule_type = self.config['loss_params']['beta_schedule']
        if beta_schedule_type == 'linear':
            self.beta_schedule = betaLinearScheduler(**self.config['loss_params']['beta_params'])
        elif beta_schedule_type == 'cyclic_linear':
            self.beta_schedule = betaCyclicLinearScheduler(**self.config['loss_params']['beta_params'], n_epochs=num_epochs)
        
        
        # Initialize optimizer discriminator
        optimizer_disc = self.init_optimizer(num_epochs=num_epochs,
                                             num_steps_per_epoch=num_steps_per_epoch,
                                             mode='discriminator')
        self.disc_state = train_state.TrainState.create(apply_fn=self.disc_state.apply_fn,
                                        params=self.disc_state.params,
                                        tx=optimizer_disc)
        
    def create_jitted_functions(self):
        """
        Creates jitted versions of the training and evaluation functions.
        If self.debug is True, not jitting is applied.
        """
        generator_step, discriminator_step, eval_step = self.create_functions()
        if self.debug:  # Skip jitting
            print('Skipping jitting due to debug=True')
            self.generator_step = generator_step
            self.discriminator_step = discriminator_step
            self.eval_step = eval_step
        else:
            self.generator_step = jax.jit(generator_step)
            self.discriminator_step = jax.jit(discriminator_step)
            self.eval_step = jax.jit(eval_step)

    
    def create_functions(self) -> Tuple[Callable[[train_state.TrainState, Any], Tuple[train_state.TrainState, Dict]],
                                        Callable[[train_state.TrainState, Any], Tuple[train_state.TrainState, Dict]]]:
        """
        Creates and returns functions for the training and evaluation step. The
        functions take as input the training state and a batch from the train/
        val/test loader. Both functions are expected to return a dictionary of
        logging metrics, and the training function a new train state. This
        function needs to be overwritten by a subclass. The train_step and
        eval_step functions here are examples for the signature of the functions.
        """
        def generator_step(state : train_state.TrainState,
                           key : jax.random.PRNGKey,
                           batch : Any,
                           beta : float,
                           lambda_adv : float):
            loss_fn = lambda params: self.generator_class.loss(self.generator, 
                                                               params, 
                                                               key,
                                                               batch, 
                                                               self.discriminator.bind({'params': self.disc_state.params}), 
                                                               beta,
                                                               lambda_adv)  # Loss function
            (loss, budgets), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)  # Get loss and gradients for loss
            state = state.apply_gradients(grads=grads)  # Optimizer update step
            return state, loss, budgets
        
        def discriminator_step(state : train_state.TrainState,
                               key : jax.random.PRNGKey,
                               batch : Any):
            loss_fn = lambda params: self.discriminator_class.loss(self.discriminator, 
                                                                   params, 
                                                                   key,
                                                                   batch, 
                                                                   self.generator.bind({'params': self.gen_state.params}))
            loss, grads = jax.value_and_grad(loss_fn)(state.params)
            state = state.apply_gradients(grads=grads)
            return state, loss
        
        def eval_step(state : train_state.TrainState, 
                      key : jax.random.PRNGKey, 
                      batch : Any,
                      beta : float, 
                      lambda_adv : float):
            return self.generator_class.loss(self.generator, 
                                             state.params, 
                                             key, 
                                             batch,
                                             self.discriminator.bind({'params': self.disc_state.params}),
                                             beta,
                                             lambda_adv)  # Loss function
        return generator_step, discriminator_step, eval_step
 
    def train_model(self, 
                    trainer_loader : Iterator,
                    validation_loader : Iterator,
                    num_epochs=500):
        # Create optimizer and the scheduler for the given number of epochs
        self.initialize_train_states(num_epochs, len(trainer_loader))
        # Training loop
        best_eval = 1e6 # Initialize best eval loss
        hparams = copy(self.generator_hparams)
        latent_dim = hparams.pop('latent_dim')
        filter_num = hparams.pop('filter_chn')
        update_gen_every_n_steps = self.loss_params.get('update_gen_every_n_steps', 1)
        update_disc_every_n_steps = self.loss_params.get('update_disc_every_n_steps', 1)
        for epoch_idx in range(num_epochs):
            start = time.time()
            if epoch_idx % update_disc_every_n_steps == 0:
                disc_loss = self.train_discriminator_epoch(trainer_loader, epoch=epoch_idx)
            if epoch_idx % update_gen_every_n_steps == 0:
                gen_loss, budgets = self.train_generator_epoch(trainer_loader, epoch=epoch_idx)
            stop = time.time()
            print(f'Epoch {epoch_idx} : Generator loss : {gen_loss:.4f}\tDiscriminator loss : {disc_loss:.4f}\n' +
                  f'Distortion : {budgets[0]:.4f}\tKL : {budgets[1]:.4f}\tAdversarial : {budgets[2]:.4f}\nComputations Time : {stop-start:.2f} s')
            if epoch_idx % self.check_val_every_n_epoch == 0:
                eval_loss, budgets = self.eval_model(validation_loader, epoch=epoch_idx)
                print(f'Epoch : {epoch_idx}\tEval loss : {eval_loss:.4f}\tDistortion : {budgets[0]:.4f}\tKL : {budgets[1]:.4f}\tAdversarial : {budgets[2]:.4f}')
                self.save_model(prefix=f'model_f{filter_num}_', name=latent_dim)
                self.save_metrics(f'loss_history', {'step': epoch_idx, 'train_generator_loss': gen_loss, 'train_discriminator_loss' : disc_loss,  
                                                    'train_ditrotion' : budgets[0], 'train_kl' : budgets[1], 'train_adversarial' : budgets[2],
                                                    'val_generator_loss': eval_loss, 'val_ditrotion' : budgets[0], 'val_kl' : budgets[1], 'val_adversarial' : budgets[2]})
                if epoch_idx > 20:
                    if eval_loss < best_eval:
                        best_eval = eval_loss
                        self.save_model(prefix=f'best_f{filter_num}_', name=latent_dim)
                        self.save_metrics(f'best_eval_history', {'step': epoch_idx, 'val_generator_loss': eval_loss, 
                                                                 'val_ditrotion' : budgets[0], 'val_kl' : budgets[1], 'val_adversarial' : budgets[2]})
                self.generate_callback.log_generations(self.generator, self.gen_state, logger=self.logger_validation, epoch=epoch_idx)
            self.logger_training.flush()
            self.logger_recon_train.flush()
            self.logger_kl_train.flush()
            self.logger_adv_train.flush()
            self.logger_validation.flush()
            self.logger_recon_val.flush()
            self.logger_kl_val.flush()
            self.logger_adv_val.flush()

    def train_generator_epoch(self, 
                             trainer_loader : Iterator, 
                             epoch : int):
        """
        Trains the generator model for one epoch.
        
        Args:
          train_loader: The training data loader.
          epoch: The current epoch.
        """
        # Train model for one epoch, and log avg loss
        gen_losses = []
        dist_losses = []
        kl_losses = []
        adv_losses = []
        lambda_adv = self.loss_params.get('lambda_adv', 1.0)
        for batch in trainer_loader:
            beta = self.beta_schedule.getBeta(epoch)
            self.key, subkey = jax.random.split(self.key)
            self.gen_state, generator_loss, (distortion_loss, kl_loss, adv_loss) = self.generator_step(self.gen_state, subkey, batch, beta=beta, lambda_adv=lambda_adv)
            gen_losses.append(generator_loss)
            dist_losses.append(distortion_loss)
            kl_losses.append(kl_loss)
            adv_losses.append(adv_loss)
        avg_generator_loss = np.stack(jax.device_get(gen_losses)).mean()
        avg_dist_loss = np.stack(jax.device_get(dist_losses)).mean()
        avg_kl_loss = np.stack(jax.device_get(kl_losses)).mean()
        avg_adv_loss = np.stack(jax.device_get(adv_losses)).mean()

        self.logger_training.add_scalar("generator_losses", avg_generator_loss, global_step=epoch)
        self.logger_recon_train.add_scalar("distortion_loss", avg_dist_loss, global_step=epoch)
        self.logger_kl_train.add_scalar("kl_loss", avg_kl_loss, global_step=epoch)
        self.logger_adv_train.add_scalar("adversarial_loss", avg_adv_loss, global_step=epoch)
        return float(avg_generator_loss), (float(avg_dist_loss), float(avg_kl_loss), float(avg_adv_loss))
    
    def train_discriminator_epoch(self, 
                                  trainer_loader : Iterator, 
                                  epoch : int):
        """
        Trains the discriminator for one epoch.
        
        Args:
          train_loader: The training data loader.
          epoch: The current epoch.
        """
        # Train model for one epoch, and log avg loss
        disc_losses = []
        for batch in trainer_loader:
            self.disc_state, discriminator_loss = self.discriminator_step(self.disc_state, self.key, batch)
            disc_losses.append(discriminator_loss)
        avg_discriminator_loss = np.stack(jax.device_get(disc_losses)).mean()
        self.logger_training.add_scalar("discriminator_loss", avg_discriminator_loss, global_step=epoch)
        return float(avg_discriminator_loss)
    
    def eval_model(self, 
                   data_loader: Iterator,
                   epoch:int) -> float:
        """
        Evaluates the model on a dataset.
        """
        # Test model on all images of a data loader and return avg loss
        losses = []
        recon_losses = []
        kl_losses = []
        adv_losses = []
        batch_sizes = []
        lambda_adv = self.loss_params.get('lambda_adv', 1.0)
        for batch in data_loader:
            beta = self.beta_schedule.getBeta(epoch)
            loss, (distortion_loss, kl_loss, adv_loss) = self.eval_step(self.gen_state, self.fixed_key, batch, beta, lambda_adv)
            losses.append(loss)
            recon_losses.append(distortion_loss)
            kl_losses.append(kl_loss)
            adv_losses.append(adv_loss)
            batch_sizes.append(batch[0].shape[0])
        losses_np = np.stack(jax.device_get(losses)) # Convert to numpy array
        recon_losses_np = np.stack(jax.device_get(recon_losses))
        kl_losses_np = np.stack(jax.device_get(kl_losses))
        adv_losses_np = np.stack(jax.device_get(adv_losses))
        batch_sizes_np = np.stack(batch_sizes)
        avg_loss = (losses_np * batch_sizes_np).sum() / batch_sizes_np.sum() # Weighted average over batch size
        avg_recon_loss = (recon_losses_np * batch_sizes_np).sum() / batch_sizes_np.sum()
        avg_kl_loss = (kl_losses_np * batch_sizes_np).sum() / batch_sizes_np.sum()
        avg_adv_loss = (adv_losses_np * batch_sizes_np).sum() / batch_sizes_np.sum()
        
        self.logger_training.add_scalar("generator_losses", avg_loss, global_step=epoch)
        self.logger_recon_train.add_scalar("distortion_loss", avg_recon_loss, global_step=epoch)
        self.logger_kl_train.add_scalar("kl_loss", avg_kl_loss, global_step=epoch)
        self.logger_adv_train.add_scalar("adversarial_loss", avg_adv_loss, global_step=epoch)
        
        return avg_loss, (avg_recon_loss, avg_kl_loss, avg_adv_loss)
    
    def save_model(self, prefix, name):
        """
        Saves current training state at certain training iteration. Only the model
        parameters and batch statistics are saved to reduce memory footprint. To
        support the training to be continued from a checkpoint, this method can be
        extended to include the optimizer state as well.

        Args:
          step: Index of the step to save the model at, e.g. epoch.
        """
        checkpoints.save_checkpoint(ckpt_dir=self.log_dir, 
                                    target=self.gen_state.params, 
                                    prefix='generator_' + prefix,
                                    step=name, 
                                    overwrite=True)
        checkpoints.save_checkpoint(ckpt_dir=self.log_dir, 
                                    target={'params': self.disc_state.params},
                                    prefix='discriminator_' + prefix,
                                    step=name, 
                                    overwrite=True)
    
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
            directory_disc = directory + f'/discriminator_model_f{filter_num}_{latent_dim}'
        else:
            directory_gen = directory + f'/generator_best_f{filter_num}_{latent_dim}'
            directory_disc = directory + f'/discriminator_best_f{filter_num}_{latent_dim}'
        gen_params = checkpoints.restore_checkpoint(ckpt_dir=os.path.join(directory_gen, f'checkpoint'), target=self.gen_state.params)
        if not gen_params:
            raise ValueError(f'Could not load generator from {directory_gen}')
        self.gen_state = train_state.TrainState.create(apply_fn=self.generator.apply,
                                                        params=gen_params,
                                                        # Optimizer will be overwritten when training starts
                                                        tx=self.gen_state.tx if self.gen_state.tx else optax.sgd(0.1))
        disc_dictionary = checkpoints.restore_checkpoint(ckpt_dir=os.path.join(directory_disc, f'checkpoint'), target=None)
        if not disc_dictionary:
            raise ValueError(f'Could not load model from {directory_disc}')
        self.disc_state = train_state.TrainState.create(apply_fn=self.discriminator.apply,
                                                params=disc_dictionary['params'],
                                                # Optimizer will be overwritten when training starts
                                                tx=self.disc_state.tx if self.disc_state.tx else optax.sgd(0.1))
        if verbose:
            print(f'- Model loaded from {directory}')

        return self.gen_state, self.disc_state
        
    def bind_model(self):
        """
        Returns a model with parameters bound to it. Enables an easier inference
        access.

        Returns:
          The model with parameters and evt. batch statistics bound to it.
        """
        params = {'params': self.gen_state.params}
        return self.generator.bind(params)
        
def train_cylinder(args):
    # Create loaders
    trainer_loader, validation_loader = data_loader(loader_params=args.loader_params)

    # Create a trainer module with specified hyperparameters
    trainer = TrainerModule(generator_class=args.generator_class,
                            generator_hparams=args.generator_hparams,
                            optimizer_hparams_generator=args.optimizer_hparams_generator,
                            discriminator_class=args.discriminator_class,
                            discriminator_hparams=args.discriminator_hparams,
                            optimizer_hparams_discriminator=args.optimizer_hparams_discriminator,
                            loss_params=args.loss_params,
                            init_batch=next(iter(validation_loader)),
                            logger_params=args.logger_params,
                            debug=args.debug,
                            check_val_every_n_epoch=args.check_val_every_n_epoch)
    
    if args.trainer_params['verbose']:
        # Print model summary
        examp_input, _, examp_mask = next(iter(validation_loader))
        trainer.print_tabulate(examp_input[:8], examp_mask[:8])
    
    if args.trainer_params['load_checkpoint']:
        print('# - Attempting to load model from checkpoint')
        trainer.load_model(verbose=True)
    
    print('# ----- Training the model')
    trainer.train_model(trainer_loader=trainer_loader,
                        validation_loader=validation_loader,
                        num_epochs=args.epochs)

    return trainer