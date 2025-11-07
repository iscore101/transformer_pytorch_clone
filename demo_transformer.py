#!/usr/bin/env python3
# smoke test executable for custom Transformer module

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import torch
from transformer import Transformer


@dataclass(frozen=True)
class DemoConfig:
    # config params for demo
    dim_model: int = 64
    num_layers: int = 2
    num_heads: int = 4
    max_tokens: int = 32
    vocab_size: int = 128
    dim_ff: int = 128
    p_drop: float = 0.1
    batch: int = 2
    seq_len: int = 16


def _extract_top_predictions(output_logits: torch.Tensor, top_count: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    # extract top-k predictions from final timestep
    
    # args: output_logits (model output tensor), top_count (num top predictions)
    # returns: tuple of (values, indices) for top predictions
    
    # get probs for last token position
    last_token_logits = output_logits[:, -1, :]
    probability_distribution = torch.softmax(last_token_logits, dim=-1)
    
    # extract top-k
    top_values, top_indices = torch.topk(probability_distribution, k=top_count, dim=-1)
    
    return top_values, top_indices


def run_demo(configuration: DemoConfig) -> None:
    # execute demo w/ given config
    # instantiates model, runs fwd pass, displays predictions
    
    # set seed for reproducibility
    torch.manual_seed(2024)
    
    # build model
    transformer_model = Transformer(
        dim_model=configuration.dim_model,
        num_layers=configuration.num_layers,
        num_heads=configuration.num_heads,
        max_tokens=configuration.max_tokens,
        vocab_size=configuration.vocab_size,
        dim_ff=configuration.dim_ff,
        p_drop=configuration.p_drop,
    )
    
    # gen random input tokens
    input_token_ids = torch.randint(
        low=0,
        high=configuration.vocab_size,
        size=(configuration.batch, configuration.seq_len),
        dtype=torch.long
    )
    
    # run inference (no grad computation)
    with torch.no_grad():
        model_output = transformer_model(input_token_ids)
    
    # display shapes
    input_shape_str = tuple(input_token_ids.shape)
    output_shape_str = tuple(model_output.shape)
    print(f"Tokens shape: {input_shape_str} -> logits shape: {output_shape_str}")
    
    # extract and display top predictions
    prediction_values, prediction_indices = _extract_top_predictions(model_output)
    
    for batch_idx, (vals_row, idxs_row) in enumerate(zip(prediction_values, prediction_indices)):
        # format prediction strings
        prediction_strings = []
        for probability, token_idx in zip(vals_row, idxs_row):
            pred_str = f"token {token_idx.item():>3}: {probability.item():.4f}"
            prediction_strings.append(pred_str)
        
        formatted_predictions = ", ".join(prediction_strings)
        print(f"Row {batch_idx} top-5 | {formatted_predictions}")


if __name__ == "__main__":
    # run w/ default config
    default_config = DemoConfig()
    run_demo(default_config)
