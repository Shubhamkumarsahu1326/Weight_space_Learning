import torch

if not hasattr(torch.jit, 'script'):
    torch.jit.script = lambda fn=None, *args, **kwargs: fn if fn is not None else (lambda f: f)
