from typing import Callable
# -- Jax
import jax
import jax.numpy as jnp
# -- Flax (NN in JAX)
from flax import linen as nn
# -- arch_ops
from src.models.autoencoder.shared.arch_ops import MaskedConvLayer
# -- Optax
import optax
# -- Losses 
from src.utils.loss_functions import mse_loss, kl_divergence

class Encoder(nn.Module):
    filter_chn : int
    latent_dim : int
    activation_fn : Callable 

    def setup(self):
        self.mask_conv1 = MaskedConvLayer(chn_out=self.filter_chn, kernel=(7,7), padding='SAME')
        self.mask_conv2 = MaskedConvLayer(chn_out=2*self.filter_chn, kernel=(3,3), stride=(2,2), padding='SAME')
        self.mask_conv3 = MaskedConvLayer(chn_out=4*self.filter_chn, kernel=(3,3), stride=(2,2), padding='SAME')
        self.mask_conv4 = MaskedConvLayer(chn_out=8*self.filter_chn, kernel=(3,3), stride=(2,2), padding='SAME')

    @nn.compact
    def __call__(self, x, mask):
        x, mask = self.mask_conv1(x, mask)
        x = self.activation_fn(x)

        x, mask = self.mask_conv2(x, mask)
        x = self.activation_fn(x)

        x, mask = self.mask_conv3(x, mask)
        x = self.activation_fn(x)

        x, mask = self.mask_conv4(x, mask)
        x = self.activation_fn(x)

        shape = x.shape[1:3]   # Image grid to single feature vector
        mean = nn.Conv(features=self.latent_dim, kernel_size=(shape[0], shape[1]), padding='VALID')(x)
        logvar = nn.Conv(features=self.latent_dim, kernel_size=(shape[0], shape[1]), padding='VALID')(x) # Log variance constrain learned variance to be positive (as it should be for random variable)
        return mean, logvar, shape
    
class Decoder(nn.Module):
    filter_chn: int
    output_chn: int
    activation_fn : Callable

    @nn.compact
    def __call__(self, x, shape):
        x = nn.ConvTranspose(features=8*self.filter_chn, kernel_size=(shape[0], shape[1]), padding='VALID')(x)
        
        x = self.activation_fn(x)
        x = nn.Conv(features=4*self.filter_chn, kernel_size=(3,3))(x)
        x = jax.image.resize(x, shape=(x.shape[0], x.shape[1]*2, x.shape[2]*2, x.shape[3]), method='lanczos3')
        
        x = self.activation_fn(x)
        x = nn.Conv(features=2*self.filter_chn, kernel_size=(3,3))(x)
        x = jax.image.resize(x, shape=(x.shape[0], x.shape[1]*2, x.shape[2]*2, x.shape[3]), method='lanczos3')
        
        x = self.activation_fn(x)
        x = nn.Conv(features=self.filter_chn, kernel_size=(3,3))(x)
        x = jax.image.resize(x, shape=(x.shape[0], x.shape[1]*2, x.shape[2]*2, x.shape[3]), method='lanczos3')
        
        x = self.activation_fn(x)
        x = nn.Conv(features=self.output_chn, kernel_size=(7,7))(x)
        return x

class Discriminator(nn.Module):
    filter_chn: int
    activation_fn : Callable 

    def setup(self):
        if self.activation_fn == 'relu':
            self.fn = nn.relu
        elif self.activation_fn == 'leaky_relu':
            self.fn = nn.leaky_relu
        elif self.activation_fn == 'silu':
            self.fn = nn.silu
        else:
            raise ValueError("Activation function not recognized")
        self.conv1 = MaskedConvLayer(chn_out=self.filter_chn, kernel=(4,4), stride=(2,2), padding='SAME')
        self.conv2 = MaskedConvLayer(chn_out=2*self.filter_chn, kernel=(4,4), stride=(2,2), padding='SAME')
        self.conv3 = MaskedConvLayer(chn_out=4*self.filter_chn, kernel=(4,4), stride=(2,2), padding='SAME')
        self.conv4 = MaskedConvLayer(chn_out=8*self.filter_chn, kernel=(4,4), padding='SAME')
        self.conv5 = MaskedConvLayer(chn_out=1, kernel=(1,1), padding='SAME') # Output: 1 channel for binary classification

    @nn.compact
    def __call__(self, x, mask):
        x, mask = self.conv1(x, mask)
        x = self.fn(x)

        x, mask = self.conv2(x, mask)
        x = self.fn(x)
        
        x, mask = self.conv3(x, mask)
        x = self.fn(x)
        
        x, mask = self.conv4(x, mask)
        x = self.fn(x)

        logits, _ =  self.conv5(x, mask)
        return logits
    
    def loss(self, params, key, batch, generator):
        """
        Compute the loss for the discriminator, including real and fake data losses.

        Args:
            params: Parameters of the discriminator.
            batch_stats: Mutable batch statistics for layers like BatchNorm.
            batch: Real data batch.
            generator: Bound generator model for producing fake data.

        Returns:
            total_loss (float): Combined real and fake loss.
        """
        x, _, mask = batch  # Real data
        x_hat, _, _ = generator(key, x, mask)  # Generate fake data

        # Forward pass for real data 
        out_real = self.apply({'params': params}, 
                              x,
                              mask)

        # Forward pass for fake data 
        fake_logits = self.apply({'params': params}, 
                                 x_hat, 
                                 mask)

        # Unpack results
        real_logits = out_real 

        # Compute losses
        real_loss = optax.sigmoid_binary_cross_entropy(logits=real_logits, labels=jnp.ones_like(real_logits))
        fake_loss = optax.sigmoid_binary_cross_entropy(logits=fake_logits, labels=jnp.zeros_like(fake_logits))
        total_loss = jnp.mean(real_loss) + jnp.mean(fake_loss)

        return total_loss
    
class mask_Gan_VAE(nn.Module):
    """Adversarial Variational Autoencoder model with mask convolution in encoder

    Args:
        filter_chn (int): number of filters in the first convolutional layer
        latent_dim (int): dimension of the latent space
    """
    filter_chn: int
    latent_dim: int 
    activation_fn : str 

    def setup(self):
        # Better to access the encoder and decoder explicitly
        if self.activation_fn == 'relu':
            fn = nn.relu
        elif self.activation_fn == 'leaky_relu':
            fn = nn.leaky_relu
        elif self.activation_fn == 'silu':
            fn = nn.silu
        else:
            raise ValueError("Activation function not recognized")
        self.encoder = Encoder(filter_chn=self.filter_chn, latent_dim=self.latent_dim, activation_fn=fn)
        self.decoder = Decoder(filter_chn=self.filter_chn, output_chn=2, activation_fn=fn)
    
    def __call__(self, key, x, mask):
        mean, logvar, shape = self.encoder(x, mask)
        z = self.reparameterize(mean, logvar, key)
        x_hat = self.decoder(z, shape)
        return x_hat, mean, logvar
    
    def reparameterize(self, mean, logvar, key):
        # Reparameterization trick
        # multiply by 0.5 the logvar to have standard deviation
        eps = jax.random.normal(key=key, shape=mean.shape)
        return eps * jnp.exp(logvar * 0.5) + mean 
    
    def loss(self, params, key, batch, discriminator, beta=1.0, lambda_adv=1.0):
        imgs, _, mask = batch
        x_hat, mean, logvar = self.apply({'params': params}, key, imgs, mask)
        # Reconstruction loss
        distortion_loss = mse_loss(imgs*mask[...,None], x_hat*mask[...,None])
        # KL divergence loss
        kl_loss = kl_divergence(mean, logvar)
        # Adversarial loss
        fake_logits = discriminator(x_hat, mask)
        gan_loss = jnp.mean(optax.sigmoid_binary_cross_entropy(logits=fake_logits, labels=jnp.ones_like(fake_logits)))

        total_loss = distortion_loss + beta*kl_loss + lambda_adv*gan_loss
        return total_loss, (distortion_loss, kl_loss, gan_loss)
    
    @classmethod
    def __name__(self):
        return "Masked_Beta_Gan_Variational_AE"