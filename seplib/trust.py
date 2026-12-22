"""
The learned direction: one free vector per decoder layer, added on the tokens of marked (untrusted) text.
  h_l' = h_l + beta_b * dmask_bt * t_l   for every layer l, on the prompt pass only (decode steps are left unchanged).
Usage: vec = LayerVectors(model.model.layers, t_init=torch.load(path)["t"]); vec.set(betas (B,), dmask (B, T_prompt)) before the
forward, vec.clear() after. beta is the strength (1 at training; 1 - score/max score on the benchmarks); dmask may carry a per-token
strength instead of 0/1 (several documents at different strengths in one prompt).
Optional per-layer scale (2026-12-22, Gemma-3): the vector added at layer l is scale_l * t_l, with t the trained parameter. Gemma-3's
residual stream is 1,000-3,000x larger than Llama-3.1's in the middle layers, so with the Llama learning rate an unscaled t stays far too
small; scale_l = the layer's median residual norm / RESID_REF puts t on Llama's scale. save() writes the effective vectors as "t" (so every
loader works unchanged) and the trained parameter and the scale as "u" and "scale".
"""
import torch
import torch.nn as nn


class LayerVectors(nn.Module):
    """one vector per decoder-layer output; t is (L, d) float32, zero-initialised unless t_init is given"""
    def __init__(self, layers, t_init=None, d=None, scale=None):
        super().__init__()
        L = len(layers)
        t0 = torch.as_tensor(t_init, dtype=torch.float32) if t_init is not None else torch.zeros(L, d)
        assert t0.shape[0] == L, t0.shape
        self.t = nn.Parameter(t0.clone()); self.betas = None; self.dmask = None
        self.scale = None if scale is None else torch.as_tensor(scale, dtype=torch.float32)   # (L,) or None
        self.handles = [layers[l].register_forward_hook(self._make_hook(l)) for l in range(L)]

    def set(self, betas, dmask):
        self.betas = None if betas is None else torch.as_tensor(betas, dtype=torch.float32)
        self.dmask = None if dmask is None else torch.as_tensor(dmask, dtype=torch.float32)

    def clear(self):
        self.betas = None; self.dmask = None

    def eff(self):
        """the vectors actually added, (L, d): scale_l * t_l, or t without a scale"""
        return self.t if self.scale is None else self.t * self.scale.to(self.t.device)[:, None]

    def remove(self):
        for h in self.handles: h.remove()
        self.handles = []

    def _make_hook(self, l):
        def hook(mod, args, out):
            if self.betas is None or self.dmask is None: return None
            h = out[0] if isinstance(out, tuple) else out
            if self.dmask.shape != h.shape[:2]: return None
            tl = self.t[l] if self.scale is None else self.t[l] * self.scale[l].to(self.t.device)
            add = (self.betas.to(h.device)[:, None, None] * self.dmask.to(h.device)[..., None]) * tl.to(h.device)[None, None, :]
            h = h + add.to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return hook

    def save(self, path, **meta):
        extra = {} if self.scale is None else {"u": self.t.detach().cpu(), "scale": self.scale.detach().cpu()}
        torch.save({"t": self.eff().detach().cpu(), **extra, **meta}, path)

    @staticmethod
    def load(layers, path):
        st = torch.load(path, map_location="cpu")
        return LayerVectors(layers, t_init=st["t"])
