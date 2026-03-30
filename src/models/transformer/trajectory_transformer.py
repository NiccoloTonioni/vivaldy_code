import math
from typing import Any

import numpy as np

import flax.linen as nn
import jax
import jax.lax as lax
from jax import jit, vmap, lax
from functools import partial
import jax.numpy as jnp
import optax
from flax.training import train_state
from flax.core import freeze, unfreeze


class BidirSelfAttention(nn.Module): # Renamed to BidirSelfAttention
    n_embd: int
    n_head: int
    bias: bool
    dropout_rate: float

    def setup(self):
        self.c_attn = nn.Dense(features=3 * self.n_embd, use_bias=self.bias) # q, k, v
        self.c_proj = nn.Dense(features=self.n_embd, use_bias=self.bias) # output projection
        self.dropout = nn.Dropout(self.dropout_rate)

    def __call__(self, x, deterministic):
        B, T, C = x.shape
        q, k, v = jnp.split(self.c_attn(x), 3, axis=-1)

        q = q.reshape(B, T, self.n_head, C // self.n_head).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.n_head, C // self.n_head).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.n_head, C // self.n_head).transpose(0, 2, 1, 3)

        # we will use einstain sum over dot product since 4D tensor
        att = jnp.einsum('bhqd,bhkd->bhqk', q, k) / math.sqrt(k.shape[-1]) # B, n_head, T, T
        # --- Removed causal mask ---
        # bias = jnp.tril(jnp.ones((T, T), dtype=jnp.float32)) # causal mask
        # att = jnp.where(bias[None, None, :, :] == 0, -jnp.inf, att)
        att = nn.softmax(att)
        att = self.dropout(att, deterministic=deterministic)

        y = jnp.einsum('bhqk,bhvd->bhqd', att, v)
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C)
        y = self.dropout(self.c_proj(y), deterministic=deterministic)
        return y

class MLP(nn.Module):
    n_embd: int
    bias: bool
    dropout_rate: float

    @nn.compact
    def __call__(self, x, deterministic):
        x = nn.Dense(4 * self.n_embd, use_bias=self.bias)(x)
        x = nn.gelu(x)
        x = nn.Dense(self.n_embd, use_bias=self.bias)(x)
        x = nn.Dropout(self.dropout_rate)(x, deterministic=deterministic)
        return x

class Block(nn.Module):
    n_embd: int
    n_head: int
    bias: bool
    dropout_rate: float

    def setup(self):
        self.ln_1 = nn.LayerNorm(use_bias=self.bias)
        self.attn = BidirSelfAttention(n_embd=self.n_embd,  # Using BidirSelfAttention here
                                        n_head=self.n_head,
                                        bias=self.bias,
                                        dropout_rate=self.dropout_rate)
        self.ln_2 = nn.LayerNorm(use_bias=self.bias)
        self.mlp = MLP(n_embd=self.n_embd, bias=self.bias, dropout_rate=self.dropout_rate)

    def __call__(self, x, deterministic):
        x = x + self.attn(self.ln_1(x), deterministic=deterministic)
        x = x + self.mlp(self.ln_2(x), deterministic=deterministic)
        return x

class TimeEncoding(nn.Module):
    features: int
    kernel_size: int

    def setup(self):
        self.conv1 = nn.Conv(features=self.features, kernel_size=self.kernel_size)
        self.conv2 = nn.Conv(features=self.features, kernel_size=self.kernel_size)

    def __call__(self, x):
        x = self.conv1(x)
        x = nn.gelu(x)
        x = self.conv2(x)
        return nn.gelu(x)

class PositionalEncoding(nn.Module):
    max_len: int
    embedding_dim: int

    def __call__(self, x):
        position = jnp.arange(0, self.max_len)[:, jnp.newaxis]
        div_term = jnp.exp(jnp.arange(0, self.embedding_dim, 2) * -(jnp.log(10000.0) / self.embedding_dim))
        pe = jnp.zeros((self.max_len, self.embedding_dim))
        pe = pe.at[:, 0::2].set(jnp.sin(position * div_term))
        pe = pe.at[:, 1::2].set(jnp.cos(position * div_term))
        pe = pe[jnp.newaxis, ...]  # Shape (1, max_len, embedding_dim)
        return x + pe[:, :x.shape[1], :]

class InputEmbedding(nn.Module):
    embedding_dim: int
    max_len: int

    def setup(self):
        self.convolution_layer = TimeEncoding(features=self.embedding_dim, kernel_size=3)
        self.positional_encoding = PositionalEncoding(self.max_len, self.embedding_dim)

    def __call__(self, x):
        x = x[:, :, jnp.newaxis] # Add channel dimension to the input time signal
        embeddings = self.convolution_layer(x)
        return self.positional_encoding(embeddings)


class TrajctoryTransformer(nn.Module): 
    block_size: int = 1000
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 12
    dropout_rate: float = 0.0
    use_bias: bool = True

    def setup(self):
        self.signal_embed = InputEmbedding(embedding_dim=self.n_embd, max_len=self.block_size)
        self.h = [Block(n_embd=self.n_embd, n_head=self.n_head, bias=self.use_bias, dropout_rate=self.dropout_rate) for _ in range(self.n_layer)]
        self.ln_f = nn.LayerNorm(use_bias=self.use_bias)
        self.lm_head = nn.Dense(features=3, use_bias=False) # Output 3D coordinates
        self.dropout = nn.Dropout(self.dropout_rate)

    def __call__(self, idx, deterministic=True):
        B, T = idx.shape
        assert T <= self.block_size, f"Cannot forward sequence of length {T}, block_size is only: {self.block_size}"
        x = self.signal_embed(idx)
        x = self.dropout(x, deterministic=deterministic)
        for block in self.h:
            x = block(x, deterministic=deterministic)
        x = self.ln_f(x)
        outs = self.lm_head(x) # outs will now be shape (B, T, 3)
        return outs

    @classmethod
    def __name__(self):
        return "trajectory_transformer" # Modified class name
    
    