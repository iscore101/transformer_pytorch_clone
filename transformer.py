#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# lightweight decoder-only transformer w/ RMSNorm and RoPE attention

from __future__ import annotations
from typing import Tuple
import math
import torch
from torch import nn

__all__ = ["Transformer"]


# UTILITY FUNCTIONS

def _split_attention_heads(input_tensor: torch.Tensor, n_heads: int) -> torch.Tensor:
    # split last dim into attn heads
    bs, seq_len, feature_dim = input_tensor.shape
    per_head_dim = feature_dim // n_heads
    reshaped = input_tensor.reshape(bs, seq_len, n_heads, per_head_dim)
    transposed = reshaped.transpose(1, 2)
    return transposed.contiguous()


def _apply_rope_rotation(query_t: torch.Tensor, key_t: torch.Tensor, 
                         cosine: torch.Tensor, sine: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # apply rotary position embedding transformation
    # rotation happens pairwise on even/odd indices
    
    # extract even and odd indexed elements
    q_evens, q_odds = query_t[..., 0::2], query_t[..., 1::2]
    k_evens, k_odds = key_t[..., 0::2], key_t[..., 1::2]
    
    # apply rotation formulas
    q_rotated = torch.stack([
        cosine * q_evens - sine * q_odds,
        sine * q_evens + cosine * q_odds
    ], dim=-1).flatten(-2)
    
    k_rotated = torch.stack([
        cosine * k_evens - sine * k_odds,
        sine * k_evens + cosine * k_odds
    ], dim=-1).flatten(-2)
    
    return q_rotated, k_rotated


def _create_causal_attention_mask(sequence_limit: int) -> torch.Tensor:
    # gen upper triangular mask for causal (autoregressive) attention
    # True = position should be masked out
    shape = (1, 1, sequence_limit, sequence_limit)
    upper_tri_mask = torch.triu(torch.ones(shape, dtype=torch.bool), diagonal=1)
    return upper_tri_mask


# FFN W/ GATING

class SwiGatedMLP(nn.Module):
    # multi-layer perceptron using SwiGLU activation
    
    def __init__(self, model_dim: int, intermediate_dim: int) -> None:
        super(SwiGatedMLP, self).__init__()
        # gating and expansion projections
        self.gate = nn.Linear(model_dim, intermediate_dim)
        self.up = nn.Linear(model_dim, intermediate_dim)
        # nonlinearity
        self.activation = nn.SiLU()
        # output projection
        self.down = nn.Linear(intermediate_dim, model_dim)
    
    def forward(self, input_tokens: torch.Tensor) -> torch.Tensor:
        # fwd computation w/ gated activation
        gate_output = self.activation(self.gate(input_tokens))
        up_output = self.up(input_tokens)
        combined = gate_output * up_output
        result = self.down(combined)
        return result


# MULTI-HEAD ATTN W/ RoPE

class AttentionMixer(nn.Module):
    # multi-head self-attention mechanism
    # features: RoPE positional encoding, causal masking, dropout regularization
    
    def __init__(self, model_dim: int, n_heads: int, context_length: int, dropout_prob: float) -> None:
        super(AttentionMixer, self).__init__()
        
        # validate head config
        if model_dim % n_heads:
            raise ValueError("num_heads must evenly divide embedding width")
        
        self.model_dim = model_dim
        self.n_heads = n_heads
        self.per_head_dim = model_dim // n_heads
        
        # ensure even dim for RoPE
        if self.per_head_dim % 2:
            raise ValueError("head dimension must be even to use RoPE")
        
        # Q, K, V projection layers (no bias)
        self.query = nn.Linear(model_dim, model_dim, bias=False)
        self.key = nn.Linear(model_dim, model_dim, bias=False)
        self.value = nn.Linear(model_dim, model_dim, bias=False)
        
        # output projection
        self.proj = nn.Linear(model_dim, model_dim, bias=False)
        
        # regularization
        self.dropout = nn.Dropout(dropout_prob)
        
        # RoPE frequency params
        frequency_base = 10_000.0
        freq_exponents = -2 * torch.arange(self.per_head_dim // 2, dtype=torch.float32) / self.per_head_dim
        theta_values = frequency_base ** freq_exponents
        self.register_buffer("theta", theta_values)
        
        # causal attention mask
        causal_mask = _create_causal_attention_mask(context_length)
        self.register_buffer("mask", causal_mask, persistent=False)
    
    def forward(self, input_tokens: torch.Tensor) -> torch.Tensor:
        # compute multi-head self-attention w/ RoPE
        bs, seq_len, feature_dim = input_tokens.shape
        
        # dim validation
        if feature_dim != self.model_dim:
            raise ValueError("input width does not match module width")
        
        # project to Q, K, V and split into heads
        q_proj = _split_attention_heads(self.query(input_tokens), self.n_heads)
        k_proj = _split_attention_heads(self.key(input_tokens), self.n_heads)
        v_proj = _split_attention_heads(self.value(input_tokens), self.n_heads)
        
        # type consistency check
        if q_proj.dtype != k_proj.dtype or q_proj.dtype != v_proj.dtype:
            raise TypeError("attention projections produced mismatched dtypes")
        
        # compute RoPE angles
        position_ids = torch.arange(seq_len, device=input_tokens.device, dtype=self.theta.dtype)
        angle_matrix = torch.outer(position_ids, self.theta).view(1, 1, seq_len, -1)
        cosine_vals = torch.cos(angle_matrix).to(q_proj.dtype)
        sine_vals = torch.sin(angle_matrix).to(q_proj.dtype)
        
        # apply rotary embeddings
        q_proj, k_proj = _apply_rope_rotation(q_proj, k_proj, cosine_vals, sine_vals)
        
        # compute attention scores
        attention_scores = torch.matmul(q_proj, k_proj.transpose(-2, -1))
        attention_scores = attention_scores / math.sqrt(self.per_head_dim)
        
        # apply causal mask
        mask_slice = self.mask[:, :, :seq_len, :seq_len]
        attention_scores = attention_scores.masked_fill(mask_slice, torch.finfo(attention_scores.dtype).min)
        
        # softmax and dropout
        attention_weights = torch.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # apply attention to values
        attention_output = torch.matmul(attention_weights, v_proj)
        
        # reshape back to [batch, seq, model_dim]
        attention_output = attention_output.transpose(1, 2).contiguous()
        attention_output = attention_output.view(bs, seq_len, feature_dim)
        
        # final projection
        result = self.proj(attention_output)
        return result


# TRANSFORMER DECODER BLOCK

class DecoderBlock(nn.Module):
    # complete transformer decoder layer w/ pre-norm architecture
    # attn sublayer w/ residual + FFN sublayer w/ residual
    
    def __init__(self, model_dim: int, n_heads: int, context_length: int, 
                 ff_dim: int, dropout_prob: float) -> None:
        super(DecoderBlock, self).__init__()
        
        # sublayers
        self.attn = AttentionMixer(model_dim, n_heads, context_length, dropout_prob)
        self.ffn = SwiGatedMLP(model_dim, ff_dim)
        
        # layer norm
        self.norm_attn = nn.RMSNorm(model_dim)
        self.norm_ffn = nn.RMSNorm(model_dim)
        
        # dropout for residual connections
        self.dropout = nn.Dropout(dropout_prob)
    
    def forward(self, input_tokens: torch.Tensor) -> torch.Tensor:
        # fwd pass: attn -> residual -> FFN -> residual
        
        # attn sublayer w/ residual
        normalized_input = self.norm_attn(input_tokens)
        attention_output = self.attn(normalized_input)
        residual_1 = input_tokens + self.dropout(attention_output)
        
        # FFN sublayer w/ residual
        normalized_residual = self.norm_ffn(residual_1)
        ffn_output = self.ffn(normalized_residual)
        result = residual_1 + self.dropout(ffn_output)
        
        return result


# MAIN TRANSFORMER MODEL

class Transformer(nn.Module):
    # decoder-only language model architecture
    # w/ weight tying between input/output embeddings
    
    def __init__(self, dim_model: int, num_layers: int, num_heads: int, 
                 max_tokens: int, vocab_size: int, dim_ff: int, p_drop: float) -> None:
        super(Transformer, self).__init__()
        
        # store config
        self.width = dim_model
        self.depth = num_layers
        self.heads = num_heads
        self.max_tokens = max_tokens
        self.vocab_size = vocab_size
        
        # token embeddings
        self.embedding = nn.Embedding(vocab_size, dim_model)
        
        # stack of decoder blocks
        decoder_blocks = []
        for _ in range(num_layers):
            block = DecoderBlock(dim_model, num_heads, max_tokens, dim_ff, p_drop)
            decoder_blocks.append(block)
        self.layers = nn.ModuleList(decoder_blocks)
        
        # final norm before output
        self.final_norm = nn.RMSNorm(dim_model)
    
    def forward(self, input_tokens: torch.LongTensor) -> torch.Tensor:
        # fwd pass through transformer
        # args: input_tokens (int token indices [batch_size, seq_length])
        # returns: logits (unnormalized predictions [batch_size, seq_length, vocab_size])
        
        # input validation
        if input_tokens.dim() != 2:
            raise ValueError("expected 2D tensor shaped [batch, seq_len]")
        
        if input_tokens.size(1) > self.max_tokens:
            raise ValueError(f"sequence too long; limit is {self.max_tokens} tokens")
        
        if input_tokens.dtype != torch.long:
            raise TypeError("token indices must be torch.long")
        
        # embed tokens
        hidden_states = self.embedding(input_tokens)
        
        # pass through decoder blocks
        for decoder_block in self.layers:
            hidden_states = decoder_block(hidden_states)
        
        # final norm
        hidden_states = self.final_norm(hidden_states)
        
        # project to vocab (tied weights)
        output_logits = hidden_states @ self.embedding.weight.T
        
        return output_logits
    
    def generate(self, K, V):
        # placeholder for KV-cache generation (kept for compatibility)
        pass

# SMOKE TEST

def _smoke_test() -> None:
    # quick sanity check for model instantiation and fwd pass
    torch.manual_seed(0)
    
    # small test config
    test_model = Transformer(
        dim_model=64, 
        num_layers=2, 
        num_heads=4, 
        max_tokens=32, 
        vocab_size=128, 
        dim_ff=128, 
        p_drop=0.1
    )
    
    # random token input
    test_input = torch.randint(0, test_model.vocab_size, (2, 16))
    
    # fwd pass
    test_output = test_model(test_input)
    
    print("Sanity", tuple(test_output.shape))


if __name__ == "__main__":
    _smoke_test()
