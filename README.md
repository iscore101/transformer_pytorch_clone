# pytorch clone stuff

## autodiff_clone.ipynb
basic autodiff implementation w/ computational graph nodes
- supports add, mult, sub, div, exp, pow operations
- builds graph via Node classes (InputNode, AddNode, MultNode, etc)
- backprop via queue-based gradient computation
- pretty barebones but functional

## autograd_clone.ipynb  
pytorch-style autograd engine
- has Layer class for fully connected layers
- activation funcs: sigmoid  
- loss funcs: softmax cross-entropy, MSE
- includes SGD and Adam optimizers
- caches values for backward passes

## transformer.py
decoder-only transformer (LLaMA-2 inspired)
- RoPE positional embeddings instead of learned pos encodings
- multi-head self-attention w/ causal masking
- SwiGLU gated activations in FFN
- RMSNorm instead of LayerNorm
- weight tying between input/output embeddings
- supports gradient flow, dropout, all that good stuff

## transformer.ipynb
notebook version of transformer.py
- same implementation but w/ more inline comments and architecture notes
- includes hyperparameter overview
- useful for understanding the model structure

## test_transformer.py
pytest test suite for transformer
- tests utility funcs: head splitting, RoPE rotation, causal masks
- tests all components: SwiGatedMLP, AttentionMixer, DecoderBlock
- tests full Transformer model: forward pass, gradient flow, weight tying
- integration tests for train/eval modes
- pretty thorough, ~489 lines

## demo_transformer.py
quick smoke test / demo script
- instantiates small transformer model
- runs forward pass on random tokens
- prints shapes and top-5 predictions
- useful for checking if everything works

## text_transformer.ipynb  
training notebook for text generation
- trains transformer on tiny shakespeare dataset
- includes tokenizer, data loading, training loop
- generates shakespeare-style text
- saved model checkpoints in data/
