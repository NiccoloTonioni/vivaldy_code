import os 
import json
import numpy as np
from copy import copy
from typing import Any, Optional, Tuple, Iterator, Dict, Callable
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

    def __init__(self, input_imgs, input_mask, fixed_key, every_n_epochs=100):
        super().__init__()
        self.input_imgs = input_imgs  # Images to reconstruct during training
        self.input_mask = input_mask  # Mask to propagate during training
        self.every_n_epochs = every_n_epochs  # Only save those images every N epochs (otherwise tensorboard gets quite large)
        self.fixed_key = fixed_key

    def log_generations(self, model, state, logger, epoch):
        if epoch % self.every_n_epochs == 0:
            reconst_imgs, _, _ = model.apply({'params': state.params}, self.input_imgs, self.input_mask, self.fixed_key)
            reconst_imgs = jax.device_get(reconst_imgs * self.input_mask[...,None])
            rcnst_imgs_scaled = scale_tensor(reconst_imgs, target_range=[0, 1])
            in_imgs = jax.device_get(self.input_imgs * self.input_mask[...,None])
            in_imgs_scaled = scale_tensor(in_imgs, target_range=[0, 1])
            # Plot and add to tensorboard
            imgs = np.stack([in_imgs_scaled, rcnst_imgs_scaled], axis=1).reshape(-1, *self.input_imgs.shape[1:]) # Stack in axis 1. Then flatten axis 0 and 1
            imgs = jax_to_torch(imgs)
            grid = torchvision.utils.make_grid(imgs, nrow=2, normalize=True, value_range=(0,1))
            logger.add_image("Reconstructions", grid, global_step=epoch)
            # logger.add_image("Reconstructions u", grid[0], global_step=epoch, dataformats='HW')
            # logger.add_image("Reconstructions v", grid[1], global_step=epoch, dataformats='HW')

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
    """Trainer module for autoencoder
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
                 model_class : nn.Module,
                 model_hparams : Dict[str, Any],
                 optimizer_hparams : Dict[str, Any],
                 init_batch : Any,
                 beta_schedule : str,
                 beta_hparams : Dict[str, Any],
                 seed : int = 42,
                 logger_params : Dict[str, Any] = None,
                 debug : bool = False,
                 check_val_every_n_epoch : int = 1,
                 **kwargs):
        
        super().__init__()

        self.model_class = model_class
        self.model_hparams = model_hparams
        self.optimizer_hparams = optimizer_hparams
    
        init_imgs, _, init_mask = init_batch
        self.init_imgs = init_imgs[:8]
        self.init_mask = init_mask[:8]
        
        self.seed = seed
        self.fixed_key = jax.random.PRNGKey(seed)
        
        self.check_val_every_n_epoch = check_val_every_n_epoch
        self.debug = debug

        self.beta_hparams = beta_hparams
        
        # Set of hyperparameters to save
        self.config = {
            'model_class': model_class.__name__,
            'model_hparams': model_hparams,
            'optimizer_hparams': optimizer_hparams,
            'beta_schedule' : beta_schedule,
            'beta_hparams': beta_hparams,
            'logger_params': logger_params,
            'check_val_every_n_epoch': check_val_every_n_epoch,
            'seed': self.seed
        }
        self.config.update(kwargs)
        # Create empty model. Note: no parameters yet
        self.model = self.model_class(**self.model_hparams)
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
            log_dir = os.path.join(base_log_dir, self.config["model_class"])
            if 'logger_name' in logger_params:
                log_dir = os.path.join(log_dir, logger_params['logger_name'])
        # Prepare logging
        hparams = copy(self.model_hparams)
        latent_dim = hparams.pop('latent_dim')
        log_dir = os.path.join(log_dir, f'latent_space_{latent_dim}')
        self.log_dir = log_dir
        self.generate_callback = GenerateCallback(self.init_imgs, self.init_mask, every_n_epochs=self.check_val_every_n_epoch, fixed_key=self.fixed_key)
        self.logger_training = SummaryWriter(log_dir=self.log_dir+"/training")
        self.logger_recon_train = SummaryWriter(log_dir=self.log_dir+"/recon_training")
        self.logger_kl_train = SummaryWriter(log_dir=self.log_dir+"/kl_training")
        self.logger_validation = SummaryWriter(log_dir=self.log_dir+"/validation")
        self.logger_recon_val = SummaryWriter(log_dir=self.log_dir+"/recon_validation")
        self.logger_kl_val = SummaryWriter(log_dir=self.log_dir+"/kl_validation")
        if not os.path.isfile(os.path.join(log_dir, 'hparams.json')):
            os.makedirs(os.path.join(log_dir, 'metrics/'), exist_ok=True)
            with open(os.path.join(log_dir, 'hparams.json'), 'w') as f:
                json.dump(self.config, f, indent=4)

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
        
    def print_tabulate(self,
                       exmp_input : Any,
                       exmp_mask : Any):
        """
        Prints a summary of the Module represented as table.

        Args:
          exmp_input: An input to the model with which the shapes are inferred.
        """
        print(self.model.tabulate(jax.random.PRNGKey(0), exmp_input, exmp_mask, self.fixed_key))
    
    def init_optimizer(self,
                       num_epochs : int,
                       num_steps_per_epoch : int):
        """
        Initializes the optimizer and learning rate scheduler.

        Args:
          num_epochs: Number of epochs the model will be trained for.
          num_steps_per_epoch: Number of training steps per epoch.
        """
        hparams = copy(self.optimizer_hparams)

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
        # Initialize training state
        self.state = train_state.TrainState.create(apply_fn=self.state.apply_fn,
                                       params=self.state.params,
                                       tx=optimizer)
        
        beta_schedule_type = self.config['beta_schedule']
        if beta_schedule_type == 'linear':
            self.beta_schedule = betaLinearScheduler(**self.beta_hparams)
        elif beta_schedule_type == 'cyclic_linear':
            self.beta_schedule = betaCyclicLinearScheduler(**self.beta_hparams, n_epochs=num_epochs)
        
    def create_jitted_functions(self):
        """
        Creates jitted versions of the training and evaluation functions.
        If self.debug is True, not jitting is applied.
        """
        train_step, eval_step = self.create_functions()
        if self.debug:  # Skip jitting
            print('Skipping jitting due to debug=True')
            self.train_step = train_step
            self.eval_step = eval_step
        else:
            self.train_step = jax.jit(train_step)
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
        def train_step(state : train_state.TrainState,
                       batch : Any,
                       beta_loss : float,
                       key: jax.random.PRNGKey):
            loss_fn = lambda params: self.model_class.loss(self.model, params, batch, beta_loss, key)  # Loss function
            (loss, (recon_budget, kl_budget) ), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)  # Get loss and gradients w.r.t. params
            state = state.apply_gradients(grads=grads)  # Optimizer update step
            return state, loss, recon_budget, kl_budget
        def eval_step(state : train_state.TrainState,
                      batch : Any,
                      beta_loss : float,
                      fixed_key: jax.random.PRNGKey):
            loss, (recon_budget, kl_budget) = self.model_class.loss(self.model, state.params, batch, beta_loss, fixed_key)
            return loss, recon_budget, kl_budget
        return train_step, eval_step
 
    def train_model(self, 
                    trainer_loader : Iterator,
                    validation_loader : Iterator,
                    test_loader : Optional[Iterator] = None,
                    num_epochs=500):
        # Create optimizer and the scheduler for the given number of epochs
        self.init_optimizer(num_epochs, len(trainer_loader))
        # Training loop
        best_eval = 1e6 # Initialize best eval loss
        generate_callback_every_n_epochs = 10*self.check_val_every_n_epoch
        hparams = copy(self.model_hparams)
        latent_dim = hparams.pop('latent_dim')
        for epoch_idx in range(num_epochs):
            start = time.time()
            train_loss, train_recon, train_kl = self.train_epoch(trainer_loader, epoch=epoch_idx)
            stop = time.time()
            self.logger_training.add_scalar("loss", train_loss, global_step=epoch_idx)
            self.logger_recon_train.add_scalar('budgets', train_recon, global_step=epoch_idx)
            self.logger_kl_train.add_scalar('budgets', train_kl, global_step=epoch_idx)
            print(f'Epoch {epoch_idx}: Train loss: {train_loss:.4f},\t\tRecon budget: {train_recon:.4f},\tKL budget: {train_kl:.4f}\tComputations Time: {stop-start:.2f} s')
            if epoch_idx % self.check_val_every_n_epoch == 0:
                eval_loss, eval_recon, eval_kl = self.eval_model(validation_loader, epoch=epoch_idx)
                print(f'Epoch {epoch_idx}: Eval loss: {eval_loss:.4f},\t\tRecon budget: {eval_recon:.4f},\tKL budget: {eval_kl:.4f}')
                self.logger_validation.add_scalar('loss', eval_loss, global_step=epoch_idx)
                self.logger_recon_val.add_scalar('budgets', eval_recon, global_step=epoch_idx)
                self.logger_kl_val.add_scalar('budgets', eval_kl, global_step=epoch_idx)
                self.save_metrics(f'loss_history', {'step': epoch_idx, 'training_loss': train_loss, 'training_recon': train_recon, 'training_kl': train_kl,
                                                    'validation_loss': eval_loss, 'eval_recon': eval_recon, 'eval_kl': eval_kl})
                self.save_model(prefix=f'vae_latest_', name=latent_dim)
                if epoch_idx > 40:
                    if eval_loss < best_eval:
                        best_eval = eval_loss
                        self.save_model(prefix=f'vae_best_', name=latent_dim)
                        self.save_metrics(f'best_eval_history', {'step': epoch_idx, 'best_eval': best_eval, 'eval_recon': eval_recon, 'eval_kl': eval_kl})
                if epoch_idx % generate_callback_every_n_epochs == 0:
                    self.generate_callback.log_generations(self.model, self.state, logger=self.logger_validation, epoch=epoch_idx)
                self.logger_validation.flush()
                self.logger_recon_val.flush()
                self.logger_kl_val.flush()
            self.logger_training.flush()
            self.logger_recon_train.flush()
            self.logger_kl_train.flush()

    def train_epoch(self, 
                    trainer_loader : Iterator, 
                    epoch : int):
        """
        Trains the model for one epoch.
        
        Args:
          train_loader: The training data loader.
          epoch: The current epoch.
        """
        # Train model for one epoch, and log avg loss
        losses = []
        recon_loss = []
        kl_loss = []
        for batch in trainer_loader:
            beta_loss = self.beta_schedule.getBeta(epoch)
            self.key, subkey = jax.random.split(self.key)
            self.state, loss, recon_budget, kl_budget = self.train_step(self.state, batch, beta_loss, subkey)
            losses.append(loss)
            recon_loss.append(recon_budget)
            kl_loss.append(kl_budget)
        losses_np = np.stack(jax.device_get(losses))
        recon_np = np.stack(jax.device_get(recon_loss))
        kl_np = np.stack(jax.device_get(kl_loss))
        avg_loss = losses_np.mean()
        avg_recon = recon_np.mean()
        avg_kl = kl_np.mean()
        return float(avg_loss), float(avg_recon), float(avg_kl)
    
    def eval_model(self, 
                   data_loader: Iterator,
                   epoch:int) -> float:
        """
        Evaluates the model on a dataset.
        """
        # Test model on all images of a data loader and return avg loss
        losses = []
        recon_loss = []
        kl_loss = []
        batch_sizes = [] # To calculate weighted average since not evaluated at each step
        for batch in data_loader:
            beta_loss = self.beta_schedule.getBeta(epoch)
            loss, recon_budget, kl_budget = self.eval_step(self.state, batch, beta_loss, self.fixed_key)
            losses.append(loss)
            recon_loss.append(recon_budget)
            kl_loss.append(kl_budget)
            batch_sizes.append(batch[0].shape[0])
        losses_np = np.stack(jax.device_get(losses))
        recon_budgets_np = np.stack(jax.device_get(recon_loss))
        kl_budgets_np = np.stack(jax.device_get(kl_loss))
        batch_sizes_np = np.stack(batch_sizes)
        avg_loss = (losses_np * batch_sizes_np).sum() / batch_sizes_np.sum() # Weighted average over batch size
        avg_recon = (recon_budgets_np * batch_sizes_np).sum() / batch_sizes_np.sum() # Weighted average over batch size
        avg_kl = (kl_budgets_np * batch_sizes_np).sum() / batch_sizes_np.sum() # Weighted average over batch size
        return avg_loss, avg_recon, avg_kl
    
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
                                    target=self.state.params, 
                                    prefix=prefix,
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
                                                   # Optimizer will be overwritten when training starts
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
    

def train_cylinder(args):
    # Create loaders
    trainer_loader, validation_loader = data_loader(loader_params=args.loader_params)

    # Create a trainer module with specified hyperparameters
    trainer = TrainerModule(model_class=args.model_class,
                            model_hparams=args.model_hparams,
                            optimizer_hparams=args.optimizer_hparams,
                            init_batch=next(iter(validation_loader)),
                            beta_schedule=args.beta_schedule,
                            beta_hparams=args.beta_hparams,
                            logger_params=args.logger_params,
                            debug=args.debug,
                            check_val_every_n_epoch=args.check_val_every_n_epoch)
    
    if args.trainer_params['verbose']:
        # Print model summary   
        trainer.print_tabulate(next(iter(validation_loader)))
    
    if args.trainer_params['load_checkpoint']:
        print('# - Attempting to load model from checkpoint')
        trainer.load_model(verbose=True)
    
    print('# ----- Training the model')
    trainer.train_model(trainer_loader=trainer_loader,
                        validation_loader=validation_loader,
                        num_epochs=args.epochs)

    return trainer
