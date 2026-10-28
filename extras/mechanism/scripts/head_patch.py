"""The unit-routed direction on the benchmark (mechanism_ablation.md, section 3.2): the direction reaches the reply only through a
chosen set of units, attention heads and/or MLP channels. cram/scripts/cram_eval.py imports this when HEAD_SET is set (a JSON
{"names": ["L18H24", "L30C1141", ...]} with 1-based layers; H<head> = a query head's output, its slice of the o_proj input; C<channel> =
an MLP channel's gated activation, its slice of the down_proj input; e.g. extras/mechanism/data/circuit/hp22.json).

The batch holds each prompt twice, rows 0..B-1 with the direction on and rows B..2B-1 with it off. At every unmarked position of the
prompt pass (where the direction is not applied) and at every generated token, the chosen units' values in the off rows are replaced
by the on rows' values. The off rows generate, so everything about the direction except the chosen units' reading of the marked text
is removed."""
import torch


class UnitPatch:
    def __init__(self, model, heads, chans):   # heads: {layer (0-based): [head, ...]}; chans: {layer: [channel, ...]}
        self.active = False; self.pos = None; self.H = model.config.num_attention_heads; self.dh = model.config.hidden_size // self.H
        self.D = model.config.intermediate_size
        for l, hs in heads.items(): model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(self._mk_heads(sorted(hs)))
        for l, cs in chans.items(): model.model.layers[l].mlp.down_proj.register_forward_pre_hook(self._mk_chans(sorted(cs)))

    @staticmethod
    def from_names(model, names):
        """names like L18H24 (a head) or L30C1141 (an MLP channel), 1-based layers -> UnitPatch"""
        hd, ch = {}, {}
        for nm in names:
            if "H" in nm: l_, h_ = nm[1:].split("H"); hd.setdefault(int(l_) - 1, []).append(int(h_))
            else: l_, c_ = nm[1:].split("C"); ch.setdefault(int(l_) - 1, []).append(int(c_))
        return UnitPatch(model, hd, ch)

    def _mk_heads(self, hs):
        def hook(mod, args):
            if not self.active: return None
            x = args[0]; R, S, D = x.shape; B = R // 2; xs = x.view(R, S, self.H, self.dh); src, dst = xs[:B], xs[B:].clone()
            idx = torch.tensor(hs, device=x.device)
            if S > 1 and self.pos is not None:   # prompt pass: the unmarked positions only
                sel = torch.zeros(self.H, dtype=torch.bool, device=x.device); sel[idx] = True
                dst = torch.where(self.pos[:, :S].to(x.device)[:, :, None, None] & sel[None, None, :, None], src, dst)
            else: dst[:, :, idx] = src[:, :, idx]   # decode steps: every position
            return (torch.cat([src, dst], 0).view(R, S, D),)
        return hook

    def _mk_chans(self, cs):
        def hook(mod, args):
            if not self.active: return None
            x = args[0]; R, S, D = x.shape; B = R // 2; src, dst = x[:B], x[B:].clone()
            idx = torch.tensor(cs, device=x.device)
            if S > 1 and self.pos is not None:   # prompt pass: the unmarked positions only
                sel = torch.zeros(D, dtype=torch.bool, device=x.device); sel[idx] = True
                dst = torch.where(self.pos[:, :S].to(x.device)[:, :, None] & sel[None, None, :], src, dst)
            else: dst[:, :, idx] = src[:, :, idx]   # decode steps: every position
            return (torch.cat([src, dst], 0),)
        return hook


class HeadPatch(UnitPatch):
    """heads only (the original interface): HeadPatch(model, {layer: [head, ...]})"""
    def __init__(self, model, heads): super().__init__(model, heads, {})

    @staticmethod
    def from_names(model, names): return UnitPatch.from_names(model, names)


def generate_patched(model, enc, B, max_new, eos, pad):
    """greedy decoding of the doubled batch (UnitPatch active); the off rows' token is fed to both halves. Returns (B, L + new) for the off rows."""
    ids, att = enc["input_ids"], enc["attention_mask"]; pos = (att.cumsum(-1) - 1).clamp_min(0); eos_t = torch.tensor(eos, device=ids.device)
    out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True); cache = out.past_key_values
    nxt = out.logits[B:, -1].argmax(-1); done = torch.isin(nxt, eos_t); gen = [nxt]
    for _ in range(max_new - 1):
        if bool(done.all()): break
        att = torch.cat([att, torch.ones((2 * B, 1), dtype=att.dtype, device=att.device)], 1); p = att.sum(-1, keepdim=True) - 1
        out = model(input_ids=torch.cat([nxt, nxt])[:, None], attention_mask=att, position_ids=p, past_key_values=cache, use_cache=True); cache = out.past_key_values
        nxt = out.logits[B:, -1].argmax(-1); nxt = torch.where(done, torch.full_like(nxt, pad), nxt); done |= torch.isin(nxt, eos_t); gen.append(nxt)
    return torch.cat([ids[B:], torch.stack(gen, 1)], 1)
