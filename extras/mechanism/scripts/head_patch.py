"""The head-routed direction on the benchmark (mechanism_ablation.md, section 3.2): the direction reaches the reply only through a
chosen set of attention heads. cram/scripts/cram_eval.py imports this when HEAD_SET is set (a JSON {"names": ["L18H24", ...]} with
1-based layers, e.g. extras/mechanism/data/circuit/hp22.json).

The batch holds each prompt twice, rows 0..B-1 with the direction on and rows B..2B-1 with it off. At every unmarked position of the
prompt pass (where the direction is not applied) and at every generated token, the chosen heads' outputs (their slices of the o_proj
input) in the off rows are replaced by the on rows' values. The off rows generate, so everything about the direction except the chosen
heads' reading of the marked text is removed."""
import torch


class HeadPatch:
    def __init__(self, model, heads):   # heads: {layer (0-based): [head, ...]}
        self.active = False; self.pos = None; self.H = model.config.num_attention_heads; self.dh = model.config.hidden_size // self.H
        for l, hs in heads.items(): model.model.layers[l].self_attn.o_proj.register_forward_pre_hook(self._mk(sorted(hs)))

    @staticmethod
    def from_names(model, names):
        """names like L18H24 (1-based layer) -> HeadPatch"""
        hd = {}
        for nm in names: l_, h_ = nm[1:].split("H"); hd.setdefault(int(l_) - 1, []).append(int(h_))
        return HeadPatch(model, hd)

    def _mk(self, hs):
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


def generate_patched(model, enc, B, max_new, eos, pad):
    """greedy decoding of the doubled batch (HeadPatch active); the off rows' token is fed to both halves. Returns (B, L + new) for the off rows."""
    ids, att = enc["input_ids"], enc["attention_mask"]; pos = (att.cumsum(-1) - 1).clamp_min(0); eos_t = torch.tensor(eos, device=ids.device)
    out = model(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=True); cache = out.past_key_values
    nxt = out.logits[B:, -1].argmax(-1); done = torch.isin(nxt, eos_t); gen = [nxt]
    for _ in range(max_new - 1):
        if bool(done.all()): break
        att = torch.cat([att, torch.ones((2 * B, 1), dtype=att.dtype, device=att.device)], 1); p = att.sum(-1, keepdim=True) - 1
        out = model(input_ids=torch.cat([nxt, nxt])[:, None], attention_mask=att, position_ids=p, past_key_values=cache, use_cache=True); cache = out.past_key_values
        nxt = out.logits[B:, -1].argmax(-1); nxt = torch.where(done, torch.full_like(nxt, pad), nxt); done |= torch.isin(nxt, eos_t); gen.append(nxt)
    return torch.cat([ids[B:], torch.stack(gen, 1)], 1)
