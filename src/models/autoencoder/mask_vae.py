from typing import Callable
# -- Jax
import jax
import jax.numpy as jnp
# -- Flax (NN in JAX)
from flax import linen as nn
# -- arch_ops
from src.models.autoencoder.shared.arch_ops import MaskedConvLayer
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
    
class mask_VAE(nn.Module):
    """Variational Autoencoder model with mask convolution in encoder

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
    
    def __call__(self, x, mask, key):
        mean, logvar, shape = self.encoder(x, mask)
        z = self.reparameterize(mean, logvar, key)
        x_hat = self.decoder(z, shape)
        return x_hat, mean, logvar
    
    def reparameterize(self, mean, logvar, key):
        # Reparameterization trick
        # multiply by 0.5 the logvar to have standard deviation
        eps = jax.random.normal(key=key, shape=mean.shape)
        return eps * jnp.exp(logvar * 0.5) + mean 
    
    def loss(self, params, batch, beta, key):
        imgs, _, mask = batch
        x_hat, mean, logvar = self.apply({'params': params}, imgs, mask, key)
        # Reconstruction loss
        recon_loss = mse_loss(imgs*mask[...,None], x_hat*mask[...,None])
        # KL divergence loss
        kl_loss = kl_divergence(mean, logvar)
        loss = recon_loss + beta*kl_loss
        return loss, (recon_loss, beta*kl_loss)
    
    @classmethod
    def __name__(self):
        return "Masked_Beta_Variational_AE"