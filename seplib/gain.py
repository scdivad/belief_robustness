"""Attention-bias gain carrier (belief robustness plan v2, experiment 1).
A beta-scaled negative bias on the attention logits of the marked (data) keys, every query, every head, at the chosen layers:
  softmax(QK^T / sqrt(d) + b)   with   b[., key j] = -gain * beta * m_j   on marked keys m_j = 1, 0 elsewhere.
Multiplicative on the attention weight of each marked key (factor exp(-gain * beta), then the softmax renormalises), per token,
never written into the residual stream, so it cannot break the output format the way a large additive vector does. Applied at
the prompt pass AND at every decode step (the marked keys stay in the cache), unlike TrustVector which edits the prompt pass only.
Same API as seplib.trust.TrustVector: set(betas (B,), dmask (B, T_prompt)) before a forward/generate, clear() after.
Implementation: a forward pre-hook on each self_attn adds the bias to the additive float attention mask (eager / the project's
"sep_attn" implementation, whose mask is always materialised) or passes it as `position_bias` (sdpa)."""
import os
import torch
import torch.nn as nn
_NOCACHE = bool(os.environ.get("SEP_GAIN_NOCACHE"))   # debugging: rebuild the biased mask at every layer


class AttnGain(nn.Module):
    def __init__(self, layers, gain=1.0, layer_ids=None):
        super().__init__()
        self.gain = float(gain); self.betas = None; self.dmask = None; self.handles = []; self._cache = (None, None)
        self.layer_ids = list(range(len(layers))) if layer_ids is None else list(layer_ids)
        self.impl = getattr(getattr(layers[0].self_attn, "config", None), "_attn_implementation", "eager")
        for i in self.layer_ids:
            self.handles.append(layers[i].self_attn.register_forward_pre_hook(self._hook, with_kwargs=True))

    def set(self, betas, dmask):
        self._cache = (None, None)
        self.betas = None if betas is None else torch.as_tensor(betas, dtype=torch.float32)
        self.dmask = None if dmask is None else torch.as_tensor(dmask, dtype=torch.float32)

    def clear(self):
        self.betas = None; self.dmask = None; self._cache = (None, None)

    def remove(self):
        for h in self.handles: h.remove()
        self.handles = []

    def _hook(self, mod, args, kwargs):
        if self.betas is None or self.dmask is None:
            return None
        h = kwargs.get("hidden_states", args[0] if args else None)
        # the same mask tensor reaches every layer of one forward: build the biased mask once and reuse it (32x less work)
        am0 = kwargs.get("attention_mask"); ck = (None if am0 is None else am0.data_ptr(), tuple(h.shape[:2]), None if am0 is None else tuple(am0.shape))
        if am0 is not None and self._cache[0] == ck and not _NOCACHE:
            kwargs["attention_mask"] = self._cache[1]; return args, kwargs
        B, Q = h.shape[:2]
        if self.dmask.shape[0] != B:
            return None
        am = kwargs.get("attention_mask"); cp = kwargs.get("cache_position")
        # key length: from the materialised mask (eager / sep_attn, also at decode steps), else from cache_position, else Q
        K = int(am.shape[-1]) if am is not None else (int(cp[-1]) + 1 if cp is not None else Q)
        T = self.dmask.shape[1]
        if K < T:
            return None                                   # a forward the mask was not set for
        if cp is None: cp = torch.arange(K - Q, K, device=h.device)   # query positions
        row = (-self.gain * self.betas.to(h.device)[:, None] * self.dmask.to(h.device)).to(h.dtype)   # (B, T) bias per key
        # queries inside the marked span keep full attention to it (the segment still parses itself); only unmarked queries
        # (instruction, probe, generated tokens) read it dimly.  qmark (B, Q): 1 where the query token is marked.
        qpos = cp; inside = qpos < T
        qmark = torch.zeros((B, Q), dtype=h.dtype, device=h.device)
        if inside.any(): qmark[:, inside] = self.dmask.to(h.device)[:, qpos[inside]].to(h.dtype)
        if self.impl == "sdpa":
            bias = torch.zeros((B, 1, Q, K), dtype=h.dtype, device=h.device); bias[:, 0, :, :T] = (1 - qmark)[:, :, None] * row[:, None, :]
            kwargs["position_bias"] = bias
        else:
            if am is None:                                # no mask given: build the causal one ourselves
                causal = qpos[:, None] >= torch.arange(K, device=h.device)[None, :]
                am = torch.where(causal, 0.0, torch.finfo(h.dtype).min).to(h.dtype)[None, None].expand(B, 1, Q, K)
            Kam = am.shape[-1]; Tm = min(T, Kam)
            bias = torch.zeros((B, 1, Q, Kam), dtype=am.dtype, device=am.device); bias[:, 0, :, :Tm] = ((1 - qmark)[:, :, None] * row[:, None, :Tm]).to(am.dtype)
            kwargs["attention_mask"] = am + bias
            if am0 is not None: self._cache = (ck, kwargs["attention_mask"])
        return args, kwargs
