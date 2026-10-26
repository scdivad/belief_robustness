"""
Trust vector for the belief-robustness project (Stage 1b, plan v2): h' = h + beta(d) * t on DATA tokens at one layer's output.
  beta in [0, 1] is the source's distrust (0 = fully trusted -> no change, i.e. plain ASIDE); t is a learned d-dim vector,
  initialised from the model's own "system slot minus data slot" direction S (results/cache_<model>/S_source.npy, index layer+1)
  as t0 = -init_scale * S[layer + 1]  (pushing data tokens further toward the data-slot representation).
Usage: tv = TrustVector(model_layers, layer=8, t_init=...); before each forward call tv.set(betas (B,), dmask (B, T)).
The hook applies only when the mask matches the current sequence length (prompt pass); decode steps are left unchanged:
in the current turn the model's own new tokens are not tagged - text it restated is tagged when the harness feeds it back
(reported voice), through the dmask of that later prompt.
"""
import numpy as np
import torch
import torch.nn as nn


class TrustVector(nn.Module):
    def __init__(self, layers, layer=8, t_init=None, d=None):
        super().__init__()
        t0 = torch.as_tensor(t_init, dtype=torch.float32) if t_init is not None else torch.zeros(d)
        self.t = nn.Parameter(t0.clone())
        self.layer = layer
        self.betas = None; self.dmask = None
        self.handle = layers[layer].register_forward_hook(self._hook)

    @staticmethod
    def init_from_S(S_path, layer=8, init_scale=4.0):
        S = np.load(S_path)
        return -init_scale * S[layer + 1]

    def set(self, betas, dmask):
        """betas: (B,) floats in [0, 1]; dmask: (B, T) 0/1 data-token mask in the padded coordinates of the next forward."""
        self.betas = None if betas is None else torch.as_tensor(betas, dtype=torch.float32)
        self.dmask = None if dmask is None else torch.as_tensor(dmask, dtype=torch.float32)

    def clear(self):
        self.betas = None; self.dmask = None

    def _hook(self, mod, args, out):
        if self.betas is None or self.dmask is None:
            return None
        h = out[0] if isinstance(out, tuple) else out
        if self.dmask.shape != h.shape[:2]:
            return None                                  # decode step / other shape: prompt-only intervention
        add = (self.betas.to(h.device)[:, None, None] * self.dmask.to(h.device)[..., None]) * self.t.to(h.device)[None, None, :]
        h = h + add.to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def save(self, path):
        torch.save({"t": self.t.detach().cpu(), "layer": self.layer}, path)

    @staticmethod
    def load(layers, path):
        st = torch.load(path, map_location="cpu")
        return TrustVector(layers, layer=st["layer"], t_init=st["t"])


class LayerVectors(nn.Module):
    """Stage 12 direction search: one free vector per decoder-layer output, h_l' = h_l + beta * t_l on the masked (marked) tokens of the
    prompt pass, every layer. Same set / clear API as TrustVector (betas (B,), dmask (B, T_prompt)); decode steps are left unchanged.
    t is (L, d) float32, zero-initialised unless t_init is given."""
    def __init__(self, layers, t_init=None, d=None):
        super().__init__()
        L = len(layers)
        t0 = torch.as_tensor(t_init, dtype=torch.float32) if t_init is not None else torch.zeros(L, d)
        assert t0.shape[0] == L, t0.shape
        self.t = nn.Parameter(t0.clone()); self.betas = None; self.dmask = None
        self.handles = [layers[l].register_forward_hook(self._make_hook(l)) for l in range(L)]

    def set(self, betas, dmask):
        self.betas = None if betas is None else torch.as_tensor(betas, dtype=torch.float32)
        self.dmask = None if dmask is None else torch.as_tensor(dmask, dtype=torch.float32)

    def clear(self):
        self.betas = None; self.dmask = None

    def remove(self):
        for h in self.handles: h.remove()
        self.handles = []

    def _make_hook(self, l):
        def hook(mod, args, out):
            if self.betas is None or self.dmask is None: return None
            h = out[0] if isinstance(out, tuple) else out
            if self.dmask.shape != h.shape[:2]: return None
            add = (self.betas.to(h.device)[:, None, None] * self.dmask.to(h.device)[..., None]) * self.t[l].to(h.device)[None, None, :]
            h = h + add.to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return hook

    def save(self, path, **meta):
        torch.save({"t": self.t.detach().cpu(), **meta}, path)

    @staticmethod
    def load(layers, path):
        st = torch.load(path, map_location="cpu")
        return LayerVectors(layers, t_init=st["t"])
