"""Static BF16 CPU/GPU placement that retains autograd through every layer.

Unlike inference weight offload, weights stay on their compute device during
backward and activation checkpoint recomputation. No quantization is used.
"""
import os
import torch


def place(model):
    ncpu = int(os.environ.get('SEP_CPU_LAYERS', '6'))
    def move(x, device):
        if isinstance(x, torch.Tensor): return x.to(device)
        if isinstance(x, tuple): return tuple(move(v, device) for v in x)
        if isinstance(x, list): return [move(v, device) for v in x]
        if isinstance(x, dict): return {k: move(v, device) for k,v in x.items()}
        return x
    def pre(device):
        def hook(module, args, kwargs): return move(args, device), move(kwargs, device)
        return hook
    # Input IDs and model-level masks remain on CUDA. Embeddings are looked up
    # on CPU, and their output returns to CUDA before the decoder forward.
    emb=model.model.embed_tokens
    emb.register_forward_pre_hook(pre('cpu'), with_kwargs=True)
    emb.register_forward_hook(lambda module,args,out: out.to('cuda'))
    for i,layer in enumerate(model.model.layers):
        device='cpu' if i < ncpu else 'cuda'
        layer.to(device)
        layer.register_forward_pre_hook(pre(device),with_kwargs=True)
    for module in (model.model.norm, model.lm_head):
        module.to('cuda')
        module.register_forward_pre_hook(pre('cuda'),with_kwargs=True)
    print(f'STATIC BF16: embeddings and {ncpu} layers on CPU; remaining layers, norm and head on CUDA',flush=True)
    return model
