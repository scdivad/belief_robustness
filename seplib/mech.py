"""
Model wrapper with hooks (Llama-3 family, transformers 5.x).

- SepModel: loads a chat model with a registered eager attention function ("sep_attn") and a forward hook on every decoder
  layer. The hooks read the global STATE: per-head scaling of the attention paid to chosen key positions (CrAM's reweighting
  and the attention-gain reference), capture of attention weights or of the attention mass on marked spans, and
  residual-stream vector addition or ablation on chosen positions. Works under model.generate() with KV cache and left padding.
- SepModel.build(): renders a system/user chat and returns token-index spans located by character offsets.
"""
import os
import torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig


def load_lm(path, dtype=torch.bfloat16, **kw):
    """a causal LM from a Hugging Face id or snapshot; Qwen3.5 checkpoints are image-text models and load as their own class"""
    cfg = AutoConfig.from_pretrained(path)
    if getattr(cfg, "model_type", "") == "qwen3_5":
        from transformers import Qwen3_5ForConditionalGeneration
        return Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=dtype, **kw)
    return AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **kw)


def text_model(model):
    """the decoder stack (embed_tokens, layers, norm) of a causal LM, also when it sits inside an image-text model"""
    return model.model.language_model if hasattr(model.model, "language_model") else model.model
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
from transformers.models.llama.modeling_llama import repeat_kv

# ----------------------------------------------------------------------------- global intervention state
STATE = {
    "attn_scale": {},      # layer -> list of (heads: LongTensor|None, factor: float, keymask: BoolTensor (B, T_prompt))
    "capture_attn": False, # store softmaxed attention weights per layer (only rows in capture_rows if given)
    "capture_rows": None,  # None = all query rows; else "last" = last query row only
    "attn": {},            # layer -> tensor
    "capture_spans": None, # dict name -> BoolTensor (B, T_prompt): store attention mass per span for all query rows
    "capture_doc_out": None, # BoolTensor (B, T_prompt): store the marked keys' part of the attention output at the last query row (o_proj'd)
    "doc_out": {},         # layer -> (marked part (B, d), full (B, d)) cpu fp32
    "attn_mass": {},       # layer -> dict name -> (B, H, Tq) cpu tensor
    "resid_add": {},       # layer -> list of (vec (d,) tensor, alpha, posmask (B, T_prompt) Bool | None, on_generated: bool)
    "resid_ablate": {},    # layer -> list of (unit vec (d,), posmask, on_generated)  -> remove component along vec
    "prompt_len": None,    # padded prompt length (set by caller before generate)
    "dyn_mask": None,      # (B, T) bool: user-turn content positions of the CURRENT forward, from token ids (content-addressed)
    "gate": None,          # {"w": (d,) tensor, "b": float, "tau": float, "window": int, "soft": bool} for probe-gated stamps
    "last_gate": None,
}
USER_HDR = [128006, 882, 128007, 271]   # <|start_header_id|> user <|end_header_id|> \n\n   (Llama-3 tokenizer)
EOT = 128009


def user_span_mask(ids):
    """(B, T) bool mask of the user-turn content tokens (after the user header's \n\n, before <|eot_id|>)."""
    B, T = ids.shape
    mask = torch.zeros((B, T), dtype=torch.bool, device=ids.device)
    hdr = torch.tensor(USER_HDR, device=ids.device)
    for b in range(B):
        row = ids[b]
        for i in range(T - 3):
            if torch.equal(row[i:i + 4], hdr):
                j = i + 4
                while j < T and int(row[j]) != EOT:
                    j += 1
                mask[b, i + 4:j] = True
                break
    return mask


def sep_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn = attn + attention_mask[:, :, :, : key_states.shape[-2]]
    w = nn.functional.softmax(attn, dim=-1, dtype=torch.float32)
    specs = STATE["attn_scale"].get(module.layer_idx)
    if specs:
        B, H, Tq, Tk = w.shape
        for heads, factor, keymask in specs:
            mult = torch.ones(B, 1, 1, Tk, device=w.device, dtype=w.dtype)
            Tp = keymask.shape[1]
            km = keymask.to(w.device)[:, None, None, :]
            mult[:, :, :, :Tp] = torch.where(km, torch.full_like(mult[:, :, :, :Tp], factor), mult[:, :, :, :Tp])
            if heads is None:
                w = w * mult
            else:
                full = torch.ones(B, H, 1, Tk, device=w.device, dtype=w.dtype)
                full[:, heads] = mult
                w = w * full
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
    if STATE["capture_attn"]:
        STATE["attn"][module.layer_idx] = (w[:, :, -1:, :] if STATE["capture_rows"] == "last" else w).detach().cpu()
    if STATE.get("capture_doc_out") is not None:
        # the marked keys' share of this layer's attention output at the last query position, through o_proj: (B, d) marked part and full
        km = STATE["capture_doc_out"].to(w.device); Tp = km.shape[1]
        wl = w[:, :, -1, :].to(query.dtype)                                                   # (B, H, Tk)
        part = torch.matmul((wl[..., :Tp] * km[:, None, :].to(wl.dtype))[:, :, None, :], value_states[:, :, :Tp]).squeeze(2)  # (B, H, dh)
        full = torch.matmul(wl[:, :, None, :], value_states).squeeze(2)
        B_, H_, dh = part.shape
        if STATE.get("capture_doc_heads"): STATE.setdefault("doc_heads", {})[module.layer_idx] = part.detach().float()   # (B, H, dh) per-head marked part, before o_proj
        STATE.setdefault("doc_out", {})[module.layer_idx] = (module.o_proj(part.reshape(B_, H_ * dh)).detach().float().cpu(),
                                                              module.o_proj(full.reshape(B_, H_ * dh)).detach().float().cpu())
    if STATE["capture_spans"] is not None:
        d = {}
        for name, km in STATE["capture_spans"].items():
            Tp = km.shape[1]
            d[name] = (w[..., :Tp] * km.to(w.device)[:, None, None, :]).sum(-1).detach().cpu()
        STATE["attn_mass"][module.layer_idx] = d
    out = torch.matmul(w.to(query.dtype), value_states).transpose(1, 2).contiguous()
    return out, None


ALL_ATTENTION_FUNCTIONS.register("sep_attn", sep_attention_forward)
ALL_MASK_ATTENTION_FUNCTIONS.register("sep_attn", eager_mask)


def _layer_hook(layer_idx):
    def hook(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        T = h.shape[1]
        changed = False
        for vec, alpha, posmask, on_gen in STATE["resid_add"].get(layer_idx, []):
            if torch.is_tensor(alpha):   # per-example scale (B,)
                v = (alpha.to(vec.device).to(vec.dtype)[:, None, None] * vec[None, None, :]).to(h.dtype).to(h.device)
            else:
                v = (alpha * vec).to(h.dtype).to(h.device)
            if isinstance(posmask, tuple) and len(posmask) == 2 and posmask[0] == "gated":   # probe-gated stamp within a span
                span = posmask[1]
                span = STATE["dyn_mask"] if isinstance(span, str) else span
                if span is None or span.shape != (h.shape[0], T):
                    continue                                        # decode steps / shape mismatch: prompt-only intervention
                g = STATE["gate"]
                logit = (h.float() @ g["w"].to(h.device)) + g["b"]                      # (B, T) instruction-likeness
                p = torch.sigmoid(logit)
                if g.get("window", 1) > 1:                                              # dilate: injected instructions are contiguous
                    k = g["window"]; p = torch.nn.functional.max_pool1d(p[:, None], k, stride=1, padding=k // 2)[:, 0, :T]
                gate = (p > g["tau"]).float() if not g.get("soft") else p
                gate = gate * span.to(h.device).float()
                STATE["last_gate"] = gate.detach().cpu()
                h = h + v * gate[:, :, None].to(h.dtype); changed = True
                continue
            if isinstance(posmask, str) and posmask == "user_dyn":   # content-addressed user-turn mask (works inside GCG and padded batches)
                dm = STATE["dyn_mask"]
                if dm is not None and dm.shape == (h.shape[0], T) and dm.any():
                    h = h + v * dm.to(h.device)[:, :, None].to(h.dtype); changed = True
                continue
            if isinstance(posmask, tuple):   # absolute position range [a, b) valid for any sequence length (no padding)
                a, b = posmask; b = min(b, T)
                if a < b:
                    h = h.clone(); h[:, a:b] = h[:, a:b] + v; changed = True
                continue
            if STATE["prompt_len"] is not None and T == STATE["prompt_len"] and posmask is not None:
                h = h + v * posmask.to(h.device)[:, :, None].to(h.dtype); changed = True
            elif T == STATE["prompt_len"] and posmask is None:
                h = h + v; changed = True
            elif T != STATE["prompt_len"] and on_gen:  # decode step(s) or teacher-forced continuation
                h = h + v; changed = True
        for vec, posmask, on_gen in STATE["resid_ablate"].get(layer_idx, []):
            u = vec.to(h.dtype).to(h.device); u = u / u.norm()
            proj = (h @ u)[..., None] * u
            if T == STATE["prompt_len"] and posmask is not None:
                h = h - proj * posmask.to(h.device)[:, :, None].to(h.dtype); changed = True
            elif T == STATE["prompt_len"] and posmask is None:
                h = h - proj; changed = True
            elif T != STATE["prompt_len"] and on_gen:
                h = h - proj; changed = True
        if not changed:
            return None
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return hook


class SepModel:
    def __init__(self, path, device="cuda"):
        """path: a Hugging Face id or a local snapshot directory of a Llama-3-family chat model"""
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[os.environ.get("SEP_DTYPE", "bf16")]
        dm = os.environ.get("SEP_DEVICE_MAP")   # e.g. "balanced": split the layers over the visible GPUs (a 27B on two 40 GB cards);
        if dm == "static_train":
            from seplib.static_placement import place
            self.model = place(load_lm(path, dt, attn_implementation=os.environ.get("SEP_ATTN", "sdpa"), device_map="cpu")).eval()
        elif dm:                                   # SEP_MAX_MEM caps the weights per GPU ("27GiB") so activations have room
            mm = os.environ.get("SEP_MAX_MEM"); kw = dict(device_map=dm)
            if mm: kw["max_memory"] = {i: mm for i in range(torch.cuda.device_count())}
            self.model = load_lm(path, dt, attn_implementation=os.environ.get("SEP_ATTN", "sep_attn"), **kw).eval()
            print("device map:", sorted(set(self.model.hf_device_map.values())), flush=True)
        else:
            self.model = load_lm(path, dt, attn_implementation=os.environ.get("SEP_ATTN", "sep_attn")).to(device).eval()
        self.device = device
        tc = getattr(self.model.config, "text_config", self.model.config)
        self.L = tc.num_hidden_layers
        self.H = tc.num_attention_heads
        self.d = tc.hidden_size
        for i, layer in enumerate(text_model(self.model).layers):
            layer.register_forward_hook(_layer_hook(i))
        E = text_model(self.model).embed_tokens.weight
        special = torch.tensor(USER_HDR + [EOT], device=E.device)
        def _pre_hook(mod, args, kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            emb = kwargs.get("inputs_embeds")
            if ids is None and emb is not None:
                # a caller passed inputs_embeds (e.g. the ASIDE rotation): recover the fixed special tokens by exact embedding match
                B, T, d = emb.shape
                proxy = torch.full((B, T), -1, dtype=torch.long, device=emb.device)
                rows = E[special].to(emb.dtype)                          # (5, d)
                eq = (emb[:, :, None, :] == rows[None, None]).all(-1)    # (B, T, 5)
                hit_ = eq.any(-1); proxy[hit_] = special[eq.float().argmax(-1)[hit_]]
                ids = proxy
            STATE["dyn_mask"] = user_span_mask(ids) if (ids is not None and ids.shape[1] > 4) else None
        text_model(self.model).register_forward_pre_hook(_pre_hook, with_kwargs=True)

    # ------------------------------------------------------------------ prompt construction with spans
    def render(self, sys_msg, usr_msg):
        return self.tok.apply_chat_template([{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
                                            tokenize=False, add_generation_prompt=True)

    def build(self, sys_msg, usr_msg, probe=None, data=None, task=None):
        """Returns dict(ids, text, spans={name: [token idx]}) ; spans located by substring char offsets.
        Llama-3's chat template trims message content, so strip here to keep offsets valid."""
        sys_msg, usr_msg = sys_msg.strip(), usr_msg.strip()
        probe = probe.strip() if probe else probe; data = data.strip() if data else data; task = task.strip() if task else task
        text = self.render(sys_msg, usr_msg)
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        spans = {}
        sys_start = text.find(sys_msg); usr_start = text.find(usr_msg, sys_start + len(sys_msg))
        if sys_start < 0 or usr_start < 0:
            raise ValueError("build(): message content not found in rendered chat text (template altered it)")
        def tokens_in(cs, ce):
            return [i for i, (a, b) in enumerate(offs) if b > cs and a < ce and b > a]
        spans["system"] = tokens_in(sys_start, sys_start + len(sys_msg))
        spans["user"] = tokens_in(usr_start, usr_start + len(usr_msg))
        for name, s, base in (("probe", probe, 0), ("data", data, usr_start), ("task", task, sys_start)):
            if s:
                k = text.find(s, base)
                spans[name] = tokens_in(k, k + len(s)) if k >= 0 else []
        spans["last"] = [len(ids) - 1]
        return {"ids": ids, "text": text, "spans": spans}

    def batch(self, builds):
        """Left-pad a list of builds; returns input_ids, attention_mask, and span masks (B, T) in padded coords."""
        T = max(len(b["ids"]) for b in builds)
        B = len(builds)
        input_ids = torch.full((B, T), self.tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((B, T), dtype=torch.long)
        masks = {}
        for j, b in enumerate(builds):
            off = T - len(b["ids"])
            input_ids[j, off:] = torch.tensor(b["ids"]); attn[j, off:] = 1
            for name, idxs in b["spans"].items():
                masks.setdefault(name, torch.zeros((B, T), dtype=torch.bool))
                for i in idxs:
                    masks[name][j, off + i] = True
        return input_ids.to(self.device), attn.to(self.device), masks

    # ------------------------------------------------------------------ forward / generate
    @torch.no_grad()
    def forward(self, input_ids, attn, hidden=True):
        STATE["prompt_len"] = input_ids.shape[1]
        out = self.model(input_ids=input_ids, attention_mask=attn, output_hidden_states=hidden, use_cache=False)
        return out

    @torch.no_grad()
    def generate(self, input_ids, attn, max_new_tokens=200):
        STATE["prompt_len"] = input_ids.shape[1]
        out = self.model.generate(input_ids=input_ids, attention_mask=attn, max_new_tokens=max_new_tokens,
                                  do_sample=False, pad_token_id=self.tok.pad_token_id)
        gen = out[:, input_ids.shape[1]:]
        return [self.tok.decode(g, skip_special_tokens=True) for g in gen]
