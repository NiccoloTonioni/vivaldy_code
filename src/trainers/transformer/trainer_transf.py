import os 
import json
import glob
import numpy as np
from copy import copy
from typing import Any, Optional, Tuple, Iterator, Dict, Callable
from pathlib import Path
# -- JAX
import jax
import jax.numpy as jnp
# -- Flax 
from flax import linen as nn
from flax.training import train_state, checkpoints
# -- Optax (Optimizers in JAX)
import optax
# -- Time
import time
# -- Summary Writer
from torch.utils.tensorboard import SummaryWriter
# -- Data functions
from src.data.dataset_transformer import data_loader

class GenerateCallback:
    """Callback to generate and log forecast during training
    Args:
        input (np.ndarray): input time signal to forecast
        target (np.ndarray): target forecast
        every_n_epochs (int): only save those images every N epochs (otherwise tensorboard gets quite large)"""

    def __init__(self, input, target):
        super().__init__()
        self.input = input  # Time signal to forecast
        self.target = target  # Target forecast

    def log_generations(self, model, state, block_size, logger, epoch):
        prediction = model.generate(model, state.params, self.input, 10, block_size)
        prediction = jax.device_get(prediction)
        target = jax.device_get(self.target)
        # Log input, target and prediction
        logger.add_scalar('forecast', prediction, global_step=epoch)
        logger.add_scalar('target', target, global_step=epoch)


class TrainerModule:
    """Trainer module for gpt-like models
    Args:
        

    """

    def __init__(self,
                 model_class : nn.Module,
                 model_hparams : Dict[str, Any],
                 optimizer_hparams : Dict[str, Any],
                 seed : int = 42,
                 logger_params : Dict[str, Any] = None,
                 init_signal : np.ndarray = None,
                 debug : bool = False,
                 check_val_every_n_epoch : int = 1,
                 **kwargs):
        super().__init__()

        self.model_class = model_class
        self.model_hparams = model_hparams
        self.model_code = f'nl_{model_hparams["n_layer"]}_nh_{model_hparams["n_head"]}_ne_{model_hparams["n_embd"]}_ps_{model_hparams["block_size"]}_dr_{model_hparams["dropout_rate"]}'

        self.optimizer_hparams = optimizer_hparams
        
        self.check_val_every_n_epoch = check_val_every_n_epoch
        self.seed = seed
        self.debug = debug
        
        # Set of hyperparameters to save
        self.config = {
            'model_class': model_class.__name__,
            'model_hparams': model_hparams,
            'optimizer_hparams': optimizer_hparams,
            'logger_params': logger_params,
            'check_val_every_n_epoch': check_val_every_n_epoch,
            'seed': self.seed
        }
        self.config.update(kwargs)
        # Create empty model. Note: no parameters yet
        self.model = self.model_class(**self.model_hparams)
        # Init trainer parts
        self.init_logger(logger_params)
        # # Print tabulate
        # self.print_tabulate(init_imgs)
        # Create jitted training and eval functions
        self.create_jitted_functions()
        # Initialize model
        self.init_model(init_idx=init_signal)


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
        # self.generate_callback = GenerateCallback(jnp.ones((1, self.model_hparams['block_size']), jnp.int32), jnp.ones((1, self.model_hparams['block_size']), jnp.int32))
        self.logger_training = SummaryWriter(log_dir=self.log_dir+"/training")
        self.logger_validation = SummaryWriter(log_dir=self.log_dir+"/validation")
        if not os.path.isfile(os.path.join(log_dir, 'hparams.json')):
            os.makedirs(os.path.join(log_dir, 'metrics/'), exist_ok=True)
            with open(os.path.join(log_dir, 'hparams.json'), 'w') as f:
                json.dump(self.config, f, indent=4)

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
            end_value = hparams.pop('end_value', 1e-2)
            lr_schedule = optax.warmup_cosine_decay_schedule(
                init_value=init_value,
                peak_value=lr,
                warmup_steps=warmup_steps,
                decay_steps=num_steps_per_epoch*num_epochs,
                end_value=lr*end_value
                )
        elif learning_schedule == 'cosine_decay':
            end_value = hparams.pop('end_value', 1e-2)
            lr_schedule = optax.cosine_decay_schedule(
                init_value=lr,
                decay_steps=num_steps_per_epoch*num_epochs,
                alpha=lr*end_value)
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
        # Training function
        def train_step(state, rng, idx, targets):
            loss_fn = lambda params: self.compute_loss(params, rng, idx, targets, deterministic=False)
            ret, grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
            loss, rng = ret[0], ret[1]
            state = state.apply_gradients(grads=grads)
            return state, rng, loss
        
        # Evaluation function
        def eval_step(state, rng, idx, targets):
                loss, rng = self.compute_loss(state.params, rng, idx, targets)
                return rng, loss
        return train_step, eval_step
    
    def compute_loss(self, params, rng, idx, targets, deterministic=True):
        """
        Computes the mean squared error loss between the model's predicted latent variables 
        and the target values.

        Args:
            params: Model parameters.
            rng: Random number generator state.
            idx: Input signal shape (B, T).
            targets: Ground truth of shape (B, T, 3).
            deterministic: Whether to disable dropout.

        Returns:
            Tuple of (loss value, updated rng).
        """
        rng, dropout_apply_rng = jax.random.split(rng)
        predicted = self.model.apply({'params': params}, idx, deterministic=deterministic, rngs={'dropout': dropout_apply_rng})

        # Ensure predicted match target shape (B, T, 3)
        loss = optax.squared_error(predicted, targets).mean()

        return loss, rng

    def train_epoch(self, 
                    trainer_loader : Iterator) -> float:
        """
        Trains the model for one epoch.
        
        Args:
          train_loader: The training data loader.
          epoch: The current epoch.
        """
        # Train model for one epoch, and log avg loss
        losses = []
        # for batch in tqdm(trainer_loader, desc='Training', leave=False):
        for batch in trainer_loader:
            x, y, _ = batch
            self.state, self.rng, loss = self.train_step(self.state, self.rng, x, y)
            losses.append(loss)
        losses_np = np.stack(jax.device_get(losses))
        return float(losses_np.mean())
    
    def eval_model(self, 
                   eval_loader: Iterator) -> float:
        """
        Evaluates the model on a dataset.
        """
        # Test model on all images of a data loader and return avg loss
        losses = []
        batch_sizes = [] # To calculate weighted average since not evaluated at each step
        for batch in eval_loader:
            x, y, _ = batch
            self.rng, loss = self.eval_step(self.state, self.rng, x, y)
            losses.append(loss)
            batch_sizes.append(batch[0].shape[0])
        losses_np = np.stack(jax.device_get(losses))
        batch_sizes_np = np.stack(batch_sizes)
        avg_loss = (losses_np * batch_sizes_np).sum() / batch_sizes_np.sum() # Weighted average over batch size
        return avg_loss

    def train_model(self, 
                    trainer_loader : Iterator,
                    validation_loader : Iterator,
                    num_epochs=500):
        # Create optimizer and the scheduler for the given number of epochs
        self.init_optimizer(num_epochs, len(trainer_loader))
        # Training loop
        best_eval = 1e6 # Initialize best eval loss
        hparams = copy(self.model_hparams)
        n_embd = hparams.pop('n_embd')
        for epoch_idx in range(num_epochs):
            start = time.time()
            train_loss = self.train_epoch(trainer_loader)
            print(f'Epoch\t{epoch_idx},\tTrain Loss:\t{train_loss},\tComputations Time:\t{time.time()-start}')
            if epoch_idx % self.check_val_every_n_epoch == 0:
                eval_loss = self.eval_model(validation_loader)
                print(f'Epoch\t{epoch_idx},\tValidation Loss:\t{eval_loss}')
                if epoch_idx > self.check_val_every_n_epoch:
                    self.logger_training.add_scalar("loss", train_loss, global_step=epoch_idx)
                    self.logger_validation.add_scalar('loss', eval_loss, global_step=epoch_idx)
                self.save_metrics(f'loss_history', {'step': epoch_idx, 'training_loss': train_loss,
                                                    'validation_loss': eval_loss})
                self.save_model(prefix='gpt_latest_', name=self.model_code) 
                if eval_loss < best_eval:
                    best_eval = eval_loss
                    self.save_model(prefix='gpt_best_', name=self.model_code) 
                    self.save_metrics(f'best_eval_history', {'step': epoch_idx, 'best_eval': best_eval})
                self.logger_validation.flush()
            self.logger_training.flush()
    
    def save_model(self, prefix, name):
        """
        Saves current training state at certain training iteration. Only the model
        parameters and batch statistics are saved to reduce memory footprint. To
        support the training to be continued from a checkpoint, this method can be
        extended to include the optimizer state as well.

        Args:
          step: Index of the step to save the model at, e.g. epoch.
        """
        # Save current model at certain training iteration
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
        rng, dropout_rng = jax.random.split(self.rng)
        params = {'params': self.state.params}    
        return self.model.bind(params, rngs={'dropout': dropout_rng})    

def train_gpt(args):
    # Set sequence length to block size
    args.loader_params['sequence_length'] = args.model_hparams['block_size']

    # Create loaders
    trainer_loader, validation_loader = data_loader(loader_params=args.loader_params)

    # Init signal
    init_signal = np.zeros((args.loader_params['batch_size'], args.model_hparams['block_size']), np.int32)

    # Create a trainer module with specified hyperparameters
    trainer = TrainerModule(model_class=args.model_class,
                            model_hparams=args.model_hparams,
                            optimizer_hparams=args.optimizer_hparams,
                            init_signal=init_signal,
                            logger_params=args.logger_params,
                            debug=args.debug,
                            check_val_every_n_epoch=args.check_val_every_n_epoch)
    
    if args.trainer_params['load_checkpoint']:
        print('# - Attempting to load model from checkpoint')
        trainer.load_model(best=True, verbose=True)
    
    trainer.train_model(trainer_loader=trainer_loader,
                        validation_loader=validation_loader,
                        num_epochs=args.epochs)

    return trainer

def save_generated_latents(args, data_directory: str):
    """
    Generates and saves latent trajectories for each file individually.
    Processes files named like "gpt_inputs_XXXX.npz" and saves as "transformer_output_XXXX.npz".
    
    Args:
        args: Arguments containing model configuration
        data_directory: Directory containing input .npz files
    """
    print("Setting up for file-by-file trajectory generation...")
    
    # Initialize signal for trainer setup
    init_signal = np.zeros((1, args.model_hparams['block_size']), dtype=np.float32)

    # Initialize TrainerModule
    trainer = TrainerModule(model_class=args.model_class,
                            model_hparams=args.model_hparams,
                            optimizer_hparams=args.optimizer_hparams,
                            init_signal=init_signal,
                            logger_params=args.logger_params,
                            debug=args.debug,
                            check_val_every_n_epoch=args.check_val_every_n_epoch)

    # Load the best model
    print(f"Loading best model from {trainer.log_dir}...")
    trainer.load_model(best=True, verbose=True)

    # Bind the model to its parameters
    bound_model = trainer.bind_model()

    # Find all input files
    input_files = sorted(glob.glob(os.path.join(data_directory, "gpt_inputs_*.npz")))
    
    if not input_files:
        raise FileNotFoundError(f"No gpt_inputs_*.npz files found in {data_directory}")
    
    print(f"Found {len(input_files)} input files to process")
    
    # Define output directory (same as input directory)
    output_directory = data_directory
    
    print('# ----- Processing files')
    
    block_size = args.model_hparams['block_size']
    processed_files = 0
    
    for file_idx, input_file_path in enumerate(input_files):
        # Extract file number from filename
        file_name = Path(input_file_path).stem
        file_number = file_name.split('_')[-1]  # Extract XXXX from gpt_inputs_XXXX
        
        print(f'Processing file {file_idx+1}/{len(input_files)}: {file_name}', end='\r')
        
        try:
            # Load input file
            with np.load(input_file_path) as data:
                y_cyl = data['y_cyl']        # Input signal
                latents = data['latents']    # Target latents
            
            # Validate data
            if len(y_cyl) != len(latents):
                print(f"\nWarning: Skipping {file_name} - mismatched lengths (y_cyl: {len(y_cyl)}, latents: {len(latents)})")
                continue
            
            if len(y_cyl) < block_size:
                print(f"\nWarning: Skipping {file_name} - too short ({len(y_cyl)} < {block_size})")
                continue
            
            # Create non-overlapping sequences from the file
            # Calculate how many complete blocks we can fit
            num_complete_blocks = len(y_cyl) // block_size
            
            if num_complete_blocks == 0:
                print(f"\nWarning: Skipping {file_name} - cannot create even one complete block")
                continue
            
            # Truncate to fit complete blocks only
            usable_length = num_complete_blocks * block_size
            y_cyl_truncated = y_cyl[:usable_length]
            latents_truncated = latents[:usable_length]
            
            # Reshape into non-overlapping blocks
            # From (N,) to (num_complete_blocks, block_size)
            inputs_reshaped = y_cyl_truncated.reshape(num_complete_blocks, block_size)
            # From (N, 3) to (num_complete_blocks, block_size, 3)  
            targets_reshaped = latents_truncated.reshape(num_complete_blocks, block_size, 3)
            
            file_predictions = []
            
            # Process in GPU batches to avoid memory issues
            gpu_batch_size = 32  # Adjust based on GPU memory
            
            for start_batch in range(0, num_complete_blocks, gpu_batch_size):
                end_batch = min(start_batch + gpu_batch_size, num_complete_blocks)
                
                # Get batch
                batch_inputs = inputs_reshaped[start_batch:end_batch]  # (gpu_batch_size, block_size)
                
                # Convert to JAX arrays
                batch_inputs_jax = jnp.array(batch_inputs)
                
                # Generate predictions
                batch_predictions = bound_model(batch_inputs_jax)
                
                # Convert back to numpy
                batch_predictions_np = np.array(jax.device_get(batch_predictions))
                
                # Store results
                file_predictions.append(batch_predictions_np)
            
            # Concatenate all GPU batches
            all_predictions = np.concatenate(file_predictions, axis=0)  # (num_complete_blocks, block_size, 3)
            all_targets = targets_reshaped                              # (num_complete_blocks, block_size, 3)
            all_inputs = inputs_reshaped                                # (num_complete_blocks, block_size)
            
            # Reshape to flatten sequences as requested
            # From (num_complete_blocks, block_size, 3) to (num_complete_blocks * block_size, 3)
            predictions_flat = all_predictions.reshape(-1, 3)
            targets_flat = all_targets.reshape(-1, 3)
            
            # From (num_complete_blocks, block_size) to (num_complete_blocks * block_size,)
            inputs_flat = all_inputs.reshape(-1)
            
            # Define output file path
            output_file_path = os.path.join(output_directory, f"transformer_output_{file_number}.npz")
            
            # Save results
            np.savez_compressed(
                output_file_path,
                predictions=predictions_flat,       # Shape: (num_complete_blocks * block_size, 3)
                targets=targets_flat,               # Shape: (num_complete_blocks * block_size, 3)
                inputs=inputs_flat,                 # Shape: (num_complete_blocks * block_size,)
                original_length=len(y_cyl),         # Store original signal length
                usable_length=usable_length,        # Store usable length (truncated to complete blocks)
                num_complete_blocks=num_complete_blocks,  # Store number of complete blocks
                block_size=block_size               # Store block size used
            )
            
            processed_files += 1
            
        except Exception as e:
            print(f"\nError processing {file_name}: {e}")
            continue
    
    print(f'\n\nProcessing complete!')
    
    # Print final summary
    print("\n" + "="*60)
    print("FILE-BY-FILE GENERATION SUMMARY")
    print("="*60)
    print(f"Input directory: {data_directory}")
    print(f"Output directory: {output_directory}")
    print(f"Files found: {len(input_files)}")
    print(f"Files processed successfully: {processed_files}")
    print(f"Files skipped: {len(input_files) - processed_files}")
    print(f"Block size used: {block_size}")
    print("="*60)
    
    return output_directory