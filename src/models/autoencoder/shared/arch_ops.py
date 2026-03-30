from typing import Callable
# -- Jax
import jax
import jax.numpy as jnp
import jax.random as random
# -- Flax (NN in JAX)
from flax import linen as nn


# class ChannelNorm(nn.Module):
#     """
#     Channel Normalization Layer (Flax Implementation)

#     Based on the "Layer Normalization" paper by Ba et al.:
#     https://arxiv.org/abs/1607.06450
#     """
#     epsilon: float = 1e-3  # Stabilization constant
#     center: bool = True    # Whether to use beta parameter
#     scale: bool = True     # Whether to use gamma parameter
#     beta_init: Optional[callable] = nn.initializers.zeros  # Initializer for beta
#     gamma_init: Optional[callable] = nn.initializers.ones  # Initializer for gamma

#     def setup(self):
#         """Define trainable parameters beta and gamma."""
#         if self.scale:
#             self.gamma = self.param('gamma', self.gamma_init, (1,))
#         else:
#             self.gamma = None

#         if self.center:
#             self.beta = self.param('beta', self.beta_init, (1,))
#         else:
#             self.beta = None

#     def _get_moments(self, inputs: jnp.ndarray) -> tuple:
#         """
#         Compute the mean and unbiased variance over the last axis (channel axis).
#         """
#         mean = jnp.mean(inputs, axis=-1, keepdims=True)
#         variance = jnp.var(inputs, axis=-1, keepdims=True, ddof=1)
#         return mean, variance

#     def __call__(self, inputs: jnp.ndarray, modulation: Optional[jnp.ndarray] = None) -> jnp.ndarray:
#         """
#         Normalize the inputs and optionally apply trainable parameters.
        
#         Args:
#             inputs: Input tensor to normalize.
#             modulation: Optional additional modulation (not used in this version).

#         Returns:
#             Normalized inputs with optional scaling and shifting.
#         """
#         mean, variance = self._get_moments(inputs)
#         normalized = (inputs - mean) / jnp.sqrt(variance + self.epsilon)

#         if self.gamma is not None:
#             normalized *= self.gamma
#         if self.beta is not None:
#             normalized += self.beta

#         return normalized
    
class MaskedConvLayer(nn.Module):
    """Masked sparse convolution implemented following 'Sparsity Invariant CNNs' by Jonas Franke et al.
    Link to article: https://arxiv.org/abs/1708.06500
    Args:
        features: number of output features
        kernel: convolutional kernel 
        stride: convolution stride
        padding: convolution padding
    Ins Call:
        x: input tensor NHWC
        mask: mask tensor NHWC
    Outs Call:
        y: output tensor
        mask: propagated mask
    """
    chn_out: int
    kernel: tuple = (3,3)
    stride: tuple = (1,1)
    padding: str = 'SAME'

    def setup(self):
        self.conv = nn.Conv(
            features=self.chn_out, 
            kernel_size=self.kernel, 
            strides=self.stride, 
            padding=self.padding, 
            use_bias=False
        )
        self.bias = self.param('bias', nn.initializers.zeros, (1, 1, 1, self.chn_out))

    def __call__(self, x: jnp.array, mask: jnp.array) -> jnp.array:
        if mask.shape[:3] != x.shape[:3]:
            raise ValueError('Mask and input tensor must have the same shape NHW, C can be different. Got {} and {}'.format(mask.shape, x.shape))
        
        if len(mask.shape) == 3:
            mask = jnp.concatenate([mask[..., None] for _ in range(x.shape[-1])], axis=-1)
            
        # Compute mask normalization
        mask_weights = jnp.ones(self.kernel + (x.shape[-1], self.chn_out))

        dn = jax.lax.conv_dimension_numbers(mask.shape,     # only ndim matters, not shape
                                            mask_weights.shape,  # only ndim matters, not shape 
                                            ('NHWC', 'HWIO', 'NHWC'))  # the important bit

        layer_mask = jax.lax.conv_general_dilated(lhs = mask,  
                                                rhs = mask_weights, # rhs = conv kernel tensor
                                                window_strides = self.stride, 
                                                padding = self.padding, 
                                                dimension_numbers = dn)     # dimension_numbers = lhs, rhs, out dimension permutation

        layer_mask = 1 / jnp.maximum(layer_mask, 1e-5)

        # Perform the convolution of masked input
        x *= mask  # Apply the mask to the input
        x = self.conv(x)
        
        # Multiply for layer mask
        y = x * layer_mask

        # Add the learnable bias
        y += self.bias

        # Propagate the mask using max pooling
        new_mask = nn.max_pool(mask, (3,3), self.stride, self.padding) # Only one channel is needed
        new_mask = new_mask[...,0]

        return y, new_mask
    

# Kernel initialization for ResNet
resnet_kernel_init = nn.initializers.variance_scaling(2.0, mode='fan_out', distribution='normal')


class ResBlock(nn.Module):
  """Res block."""

  filters: int
  conv: Callable
  norm: Callable
  act: Callable
  strides: tuple[int, int] = (1, 1)

  @nn.compact
  def __call__(
      self,
      x,
  ):
    residual = x
    y = self.conv(self.filters, (3, 3), self.strides)(x)
    y = self.norm()(y)
    y = self.act(y)
    y = self.conv(self.filters, (3, 3))(y)
    y = self.norm()(y)
    # y = self.norm(scale_init=nn.initializers.zeros_init())(y)

    if residual.shape != y.shape:
      residual = self.conv(
          self.filters, (1, 1), self.strides, name='conv_proj'
      )(residual)
      residual = self.norm(name='norm_proj')(residual)

    return residual + y