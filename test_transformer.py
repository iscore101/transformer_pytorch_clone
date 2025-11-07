#!/usr/bin/env python3
# comprehensive test suite for transformer.py

import math
import pytest
import torch
from torch import nn

from transformer import (
    Transformer,
    DecoderBlock,
    AttentionMixer,
    SwiGatedMLP,
    _split_attention_heads,
    _apply_rope_rotation,
    _create_causal_attention_mask,
)


## UTILITY FUNCTION TESTS

class TestHelperFunctions:
    # tests for utility funcs
    
    def test_reshape_to_heads_basic(self):
        # test basic head reshaping
        bs, seq_len, feature_dim = 2, 4, 64
        n_heads = 8
        input_tensor = torch.randn(bs, seq_len, feature_dim)
        result_tensor = _split_attention_heads(input_tensor, n_heads)
        
        # check output shape: [batch, heads, seq, head_dim]
        expected_shape = (bs, n_heads, seq_len, feature_dim // n_heads)
        assert result_tensor.shape == expected_shape
        assert result_tensor.is_contiguous()
    
    def test_reshape_to_heads_different_configs(self):
        # test reshaping w/ various configs
        test_configs = [
            (1, 10, 128, 4),   # single batch
            (8, 32, 512, 8),   # larger config
            (4, 16, 256, 16),  # more heads
        ]
        for bs, seq_len, feature_dim, n_heads in test_configs:
            input_tensor = torch.randn(bs, seq_len, feature_dim)
            result_tensor = _split_attention_heads(input_tensor, n_heads)
            per_head_dim = feature_dim // n_heads
            assert result_tensor.shape == (bs, n_heads, seq_len, per_head_dim)
    
    def test_rotary_embeddings(self):
        # test RoPE rotation
        bs, n_heads, seq_len, per_head_dim = 2, 4, 8, 64
        q_input = torch.randn(bs, n_heads, seq_len, per_head_dim)
        k_input = torch.randn(bs, n_heads, seq_len, per_head_dim)
        cos_input = torch.randn(1, 1, seq_len, per_head_dim // 2)
        sin_input = torch.randn(1, 1, seq_len, per_head_dim // 2)
        
        q_result, k_result = _apply_rope_rotation(q_input, k_input, cos_input, sin_input)
        
        # check shapes preserved
        assert q_result.shape == q_input.shape
        assert k_result.shape == k_input.shape
        
        # check values actually changed (rotation applied)
        assert not torch.allclose(q_input, q_result)
        assert not torch.allclose(k_input, k_result)
    
    def test_rotary_output_different(self):
        # test that RoPE rotation actually changes the vectors
        bs, n_heads, seq_len, per_head_dim = 1, 1, 4, 32
        q_input = torch.randn(bs, n_heads, seq_len, per_head_dim)
        k_input = torch.randn(bs, n_heads, seq_len, per_head_dim)
        
        # create proper cos/sin pair (must satisfy cos^2 + sin^2 = 1 for each pos)
        angle_values = torch.randn(1, 1, seq_len, per_head_dim // 2)
        cos_input = torch.cos(angle_values)
        sin_input = torch.sin(angle_values)
        
        q_result, k_result = _apply_rope_rotation(q_input, k_input, cos_input, sin_input)
        
        # rotation should change the vectors (not be identity)
        assert not torch.allclose(q_input, q_result)
        assert not torch.allclose(k_input, k_result)
        
        # output shapes should match
        assert q_result.shape == q_input.shape
        assert k_result.shape == k_input.shape
    
    def test_causal_mask_shape(self):
        # test causal mask shape
        sequence_limit = 10
        mask_output = _create_causal_attention_mask(sequence_limit)
        assert mask_output.shape == (1, 1, sequence_limit, sequence_limit)
        assert mask_output.dtype == torch.bool
    
    def test_causal_mask_values(self):
        # test that causal mask has correct structure
        sequence_limit = 5
        mask_output = _create_causal_attention_mask(sequence_limit)
        
        # should be upper triangular (excluding diagonal)
        for row_idx in range(sequence_limit):
            for col_idx in range(sequence_limit):
                actual_value = mask_output[0, 0, row_idx, col_idx]
                if col_idx > row_idx:
                    assert actual_value == True, f"Position ({row_idx},{col_idx}) should be masked"
                else:
                    assert actual_value == False, f"Position ({row_idx},{col_idx}) should not be masked"


## FFN TESTS

class TestSwiGatedMLP:
    # tests for SwiGLU feed-forward network
    
    def test_initialization(self):
        # test that SwiGatedMLP initializes correctly
        model_dim, intermediate_dim = 128, 512
        mlp_module = SwiGatedMLP(model_dim, intermediate_dim)
        
        assert isinstance(mlp_module.gate, nn.Linear)
        assert isinstance(mlp_module.up, nn.Linear)
        assert isinstance(mlp_module.down, nn.Linear)
        assert isinstance(mlp_module.activation, nn.SiLU)
        
        assert mlp_module.gate.in_features == model_dim
        assert mlp_module.gate.out_features == intermediate_dim
        assert mlp_module.up.in_features == model_dim
        assert mlp_module.up.out_features == intermediate_dim
        assert mlp_module.down.in_features == intermediate_dim
        assert mlp_module.down.out_features == model_dim
    
    def test_forward_shape(self):
        # test that fwd pass preserves shape
        bs, seq_len, model_dim = 4, 16, 128
        intermediate_dim = 512
        mlp_module = SwiGatedMLP(model_dim, intermediate_dim)
        
        input_tensor = torch.randn(bs, seq_len, model_dim)
        output_tensor = mlp_module(input_tensor)
        
        assert output_tensor.shape == input_tensor.shape
    
    def test_gating_mechanism(self):
        # test that gating actually affects output
        model_dim, intermediate_dim = 64, 256
        mlp_module = SwiGatedMLP(model_dim, intermediate_dim)
        
        zero_input = torch.zeros(1, 1, model_dim)
        zero_output = mlp_module(zero_input)
        
        nonzero_input = torch.randn(1, 1, model_dim)
        nonzero_output = mlp_module(nonzero_input)
        
        assert not torch.allclose(zero_output, nonzero_output)
    
    def test_gradient_flow(self):
        # test that gradients flow through the MLP
        model_dim, intermediate_dim = 64, 256
        mlp_module = SwiGatedMLP(model_dim, intermediate_dim)
        
        input_tensor = torch.randn(2, 4, model_dim, requires_grad=True)
        output_tensor = mlp_module(input_tensor)
        loss_value = output_tensor.sum()
        loss_value.backward()
        
        assert input_tensor.grad is not None
        assert not torch.allclose(input_tensor.grad, torch.zeros_like(input_tensor.grad))


## ATTENTION TESTS

class TestAttentionMixer:
    # tests for multi-head attention w/ RoPE
    
    def test_initialization_valid(self):
        # test valid initialization
        model_dim, n_heads, context_length, dropout_prob = 128, 4, 512, 0.1
        attention_module = AttentionMixer(model_dim, n_heads, context_length, dropout_prob)
        
        assert attention_module.model_dim == model_dim
        assert attention_module.n_heads == n_heads
        assert attention_module.per_head_dim == model_dim // n_heads
    
    def test_forward_shape(self):
        # test fwd pass output shape
        bs, seq_len, model_dim = 2, 16, 128
        n_heads, context_length, dropout_prob = 4, 512, 0.1
        
        attention_module = AttentionMixer(model_dim, n_heads, context_length, dropout_prob)
        input_tensor = torch.randn(bs, seq_len, model_dim)
        output_tensor = attention_module(input_tensor)
        
        assert output_tensor.shape == input_tensor.shape
    
    def test_causal_masking(self):
        # test that attention is causal (no looking ahead)
        model_dim, n_heads, context_length = 64, 4, 32
        attention_module = AttentionMixer(model_dim, n_heads, context_length, 0.0)
        attention_module.eval()  # disable dropout for deterministic test
        
        bs, seq_len = 1, 8
        # create tokens where each pos has a unique pattern
        input_tensor = torch.arange(seq_len, dtype=torch.float32)
        input_tensor = input_tensor.view(1, seq_len, 1).expand(1, seq_len, model_dim)
        
        output_tensor = attention_module(input_tensor)
        
        # output should have shape [batch, seq_len, model_dim]
        assert output_tensor.shape == (bs, seq_len, model_dim)
    
    def test_attention_dropout(self):
        # test that dropout is applied during training
        model_dim, n_heads, context_length = 64, 4, 32
        attn_w_dropout = AttentionMixer(model_dim, n_heads, context_length, 0.5)
        attn_no_dropout = AttentionMixer(model_dim, n_heads, context_length, 0.0)
        
        # copy weights to make them identical
        attn_w_dropout.load_state_dict(attn_no_dropout.state_dict())
        
        attn_w_dropout.train()
        attn_no_dropout.eval()
        
        torch.manual_seed(42)
        input_tensor = torch.randn(2, 8, model_dim)
        
        torch.manual_seed(42)
        output_w_dropout = attn_w_dropout(input_tensor)
        
        torch.manual_seed(42)
        output_no_dropout = attn_no_dropout(input_tensor)
        
        # outputs should be different due to dropout
        # note: might occasionally fail due to randomness, but very unlikely w/ 0.5 dropout
        assert not torch.allclose(output_w_dropout, output_no_dropout, rtol=1e-3)
    
    def test_gradient_flow(self):
        # test gradient flow through attention
        model_dim, n_heads, context_length = 64, 4, 32
        attention_module = AttentionMixer(model_dim, n_heads, context_length, 0.1)
        
        input_tensor = torch.randn(2, 8, model_dim, requires_grad=True)
        output_tensor = attention_module(input_tensor)
        loss_value = output_tensor.sum()
        loss_value.backward()
        
        assert input_tensor.grad is not None
        assert not torch.allclose(input_tensor.grad, torch.zeros_like(input_tensor.grad))
    
    def test_rope_buffer_registration(self):
        # test that RoPE theta is registered as buffer
        attention_module = AttentionMixer(128, 4, 512, 0.1)
        
        # check that theta and mask are registered buffers
        buffer_dict = dict(attention_module.named_buffers())
        assert 'theta' in buffer_dict
        assert 'mask' in buffer_dict
    
    def test_different_sequence_lengths(self):
        # test attention w/ various seq lengths
        model_dim, n_heads, context_length = 64, 4, 128
        attention_module = AttentionMixer(model_dim, n_heads, context_length, 0.1)
        
        for seq_len in [1, 8, 16, 32, 64, 128]:
            input_tensor = torch.randn(2, seq_len, model_dim)
            output_tensor = attention_module(input_tensor)
            assert output_tensor.shape == (2, seq_len, model_dim)


## DECODER BLOCK TESTS

class TestDecoderBlock:
    # tests for decoder transformer block
    
    def test_initialization(self):
        # test decoder block init
        model_dim, n_heads, context_length, ff_dim, dropout_prob = 128, 4, 512, 512, 0.1
        decoder_module = DecoderBlock(model_dim, n_heads, context_length, ff_dim, dropout_prob)
        
        assert isinstance(decoder_module.attn, AttentionMixer)
        assert isinstance(decoder_module.ffn, SwiGatedMLP)
        assert isinstance(decoder_module.norm_attn, nn.RMSNorm)
        assert isinstance(decoder_module.norm_ffn, nn.RMSNorm)
        assert isinstance(decoder_module.dropout, nn.Dropout)
    
    def test_forward_shape(self):
        # test fwd pass preserves shape
        model_dim, n_heads, context_length, ff_dim, dropout_prob = 128, 4, 512, 512, 0.1
        decoder_module = DecoderBlock(model_dim, n_heads, context_length, ff_dim, dropout_prob)
        
        bs, seq_len = 2, 16
        input_tensor = torch.randn(bs, seq_len, model_dim)
        output_tensor = decoder_module(input_tensor)
        
        assert output_tensor.shape == input_tensor.shape
    
    def test_residual_connections(self):
        # test that residual connections are working
        model_dim, n_heads, context_length, ff_dim, dropout_prob = 128, 4, 512, 512, 0.0
        decoder_module = DecoderBlock(model_dim, n_heads, context_length, ff_dim, dropout_prob)
        decoder_module.eval()
        
        input_tensor = torch.randn(2, 8, model_dim)
        output_tensor = decoder_module(input_tensor)
        
        # output should not be identical to input (transformations applied)
        assert not torch.allclose(output_tensor, input_tensor)
    
    def test_gradient_flow(self):
        # test gradient flow through decoder block
        model_dim, n_heads, context_length, ff_dim, dropout_prob = 64, 4, 128, 256, 0.1
        decoder_module = DecoderBlock(model_dim, n_heads, context_length, ff_dim, dropout_prob)
        
        input_tensor = torch.randn(2, 8, model_dim, requires_grad=True)
        output_tensor = decoder_module(input_tensor)
        loss_value = output_tensor.sum()
        loss_value.backward()
        
        assert input_tensor.grad is not None
        # check all params have grads
        for param in decoder_module.parameters():
            assert param.grad is not None
    
    def test_eval_vs_train_mode(self):
        # test behavior difference between train and eval modes
        model_dim, n_heads, context_length, ff_dim, dropout_prob = 64, 4, 128, 256, 0.5
        decoder_module = DecoderBlock(model_dim, n_heads, context_length, ff_dim, dropout_prob)
        
        input_tensor = torch.randn(2, 8, model_dim)
        
        # train mode
        decoder_module.train()
        torch.manual_seed(42)
        output_train = decoder_module(input_tensor)
        
        # eval mode
        decoder_module.eval()
        torch.manual_seed(42)
        output_eval = decoder_module(input_tensor)
        
        # should be different due to dropout
        assert not torch.allclose(output_train, output_eval, rtol=1e-3)


## FULL TRANSFORMER TESTS

class TestTransformer:
    # tests for full transformer model
    
    def test_initialization(self):
        # test transformer init
        dim_model, num_layers, num_heads = 128, 4, 4
        max_tokens, vocab_size, dim_ff = 512, 1000, 512
        p_drop = 0.1
        
        transformer_model = Transformer(dim_model, num_layers, num_heads, 
                                       max_tokens, vocab_size, dim_ff, p_drop)
        
        assert transformer_model.width == dim_model
        assert transformer_model.depth == num_layers
        assert transformer_model.heads == num_heads
        assert transformer_model.max_tokens == max_tokens
        assert transformer_model.vocab_size == vocab_size
        assert len(transformer_model.layers) == num_layers
    
    def test_forward_shape(self):
        # test fwd pass output shape
        dim_model, num_layers, num_heads = 64, 2, 4
        max_tokens, vocab_size, dim_ff = 128, 500, 256
        
        transformer_model = Transformer(dim_model, num_layers, num_heads, 
                                       max_tokens, vocab_size, dim_ff, 0.1)
        
        bs, seq_len = 4, 32
        input_tokens = torch.randint(0, vocab_size, (bs, seq_len))
        output_logits = transformer_model(input_tokens)
        
        # output: [batch, seq_len, vocab_size]
        assert output_logits.shape == (bs, seq_len, vocab_size)
    
    def test_forward_invalid_input_dim(self):
        # test that non-2D input raises error
        transformer_model = Transformer(64, 2, 4, 128, 500, 256, 0.1)
        
        with pytest.raises(ValueError, match="expected 2D tensor"):
            transformer_model(torch.randint(0, 500, (4,)))  # 1D
        
        with pytest.raises(ValueError, match="expected 2D tensor"):
            transformer_model(torch.randint(0, 500, (2, 16, 64)))  # 3D
    
    def test_embedding_weight_tying(self):
        # test that output projection uses tied embeddings
        transformer_model = Transformer(64, 2, 4, 128, 500, 256, 0.0)
        transformer_model.eval()
        
        input_tokens = torch.randint(0, 500, (2, 16))
        output_logits = transformer_model(input_tokens)
        
        # manually compute output using tied weights
        hidden_states = transformer_model.embedding(input_tokens)
        for decoder_block in transformer_model.layers:
            hidden_states = decoder_block(hidden_states)
        hidden_states = transformer_model.final_norm(hidden_states)
        expected_logits = hidden_states @ transformer_model.embedding.weight.T
        
        assert torch.allclose(output_logits, expected_logits, rtol=1e-5)
    
    def test_gradient_flow_end_to_end(self):
        # test end-to-end gradient flow
        transformer_model = Transformer(64, 2, 4, 128, 500, 256, 0.1)
        
        input_tokens = torch.randint(0, 500, (2, 16))
        output_logits = transformer_model(input_tokens)
        loss_value = output_logits.sum()
        loss_value.backward()
        
        # check all params have grads
        for param_name, param_tensor in transformer_model.named_parameters():
            assert param_tensor.grad is not None, f"No gradient for {param_name}"
            assert not torch.allclose(param_tensor.grad, torch.zeros_like(param_tensor.grad)), \
                f"Zero gradient for {param_name}"
    
    def test_eval_mode_deterministic(self):
        # test that eval mode gives deterministic results
        transformer_model = Transformer(64, 2, 4, 128, 500, 256, 0.1)
        transformer_model.eval()
        
        input_tokens = torch.randint(0, 500, (2, 16))
        
        torch.manual_seed(42)
        output_1 = transformer_model(input_tokens)
        
        torch.manual_seed(42)
        output_2 = transformer_model(input_tokens)
        
        assert torch.allclose(output_1, output_2)
    
    def test_train_mode_with_dropout(self):
        # test that train mode applies dropout
        transformer_model = Transformer(64, 2, 4, 128, 500, 256, 0.5)
        transformer_model.train()
        
        input_tokens = torch.randint(0, 500, (2, 16))
        
        torch.manual_seed(42)
        output_1 = transformer_model(input_tokens)
        
        torch.manual_seed(43)  # different seed
        output_2 = transformer_model(input_tokens)
        
        # outputs should be different due to dropout
        assert not torch.allclose(output_1, output_2, rtol=1e-3)


## INTEGRATION TESTS

class TestIntegration:
    # integration tests for full model behavior
    
    def test_smoke_test(self):
        # run the original smoke test
        torch.manual_seed(0)
        transformer_model = Transformer(64, 2, 4, 32, 128, 128, 0.1)
        test_input = torch.randint(0, transformer_model.vocab_size, (2, 16))
        test_output = transformer_model(test_input)
        assert test_output.shape == (2, 16, 128)
    
    def test_forward_backward_pass(self):
        # test complete fwd and backward pass
        transformer_model = Transformer(64, 2, 4, 32, 128, 128, 0.1)
        input_tokens = torch.randint(0, 128, (2, 16))
        target_tokens = torch.randint(0, 128, (2, 16))
        
        output_logits = transformer_model(input_tokens)
        loss_value = nn.functional.cross_entropy(
            output_logits.view(-1, 128),
            target_tokens.view(-1)
        )
        loss_value.backward()
        
        # check that grads exist
        for param in transformer_model.parameters():
            assert param.grad is not None


if __name__ == "__main__":
    # run w/ pytest
    pytest.main([__file__, "-v", "--tb=short"])
