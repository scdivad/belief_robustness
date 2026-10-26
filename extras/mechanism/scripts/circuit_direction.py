"""Sparse circuit for the learned direction: attention heads and MLP neurons as units, searched with the circuit_search solvers
(external/circuit_search, branch heads-as-units; the solvers run unchanged on the small environment defined here).

Two fixed states of the network on a stance prompt: state A = the direction off (clean), state B = the direction on at strength SCALE
on the document's tokens. The tokens after the document (the instruction's tail, the assistant header, "Response: (" and CONT tokens
of the direction-on model's own greedy reply, teacher-forced) see the direction only through what they read from the document, so the
prompt up to the end of the document is encoded once per state (a key/value cache) and every measurement is a forward over the tokens
after the document on the clean cache with the units of a set S forced to their state-B values at every one of those positions.
  heads  unit = one of 32 x 32 query heads: its slice of the o_proj input (the head's output) is set to its state-B value.
         All 1,024 heads forced = state B exactly (the heads are the only channel from the document to the later tokens).
  mlp    unit = one of 32 x 14,336 MLP channels: its down_proj input (the gated activation) is set to its state-B value.
  both   heads then mlp units in one pool (index < 1,024 = heads).
Readout (READOUT): "kl"     f(S) = 100 (1 - KL_S / KL_clean), KL_X = mean per-token KL(p_B || p_X) over the teacher-forced continuation
                             (letter token included; after the first end-of-turn token positions are ignored). 0 = clean, 100 = state B.
                   "margin" f(S) = 100 (m_S - m_clean) / (m_B - m_clean), m = the log-odds of the argued side at the "(" position, means
                             over prompts (the stance measure of the other scripts: 100 - f = the share of the pull remaining).
primary(S) = f(S); complement(S) = f(pool minus S); signal = attribution patching at the forced activations ("grad": offset B - clean;
"grad_rel": B - current). Both readouts are reported for every set that matters; the solver optimises READOUT.
Env: VEC, PROMPT_FMT, UNITS (heads|mlp|both), READOUT (kl|margin), SOLVER (mtswap_suff|mtswap|none), BUDGET (10000), PROMPTS (16),
CONT (16), SCALE (1), BS (8), CHUNK (sets per forward, 8), SINGLES=1 (heads: every single-unit sufficiency, as a table), LABEL.
Output: results/raw/circuit_direction<LABEL>.json; log on stdout."""
import copy, importlib, json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); from seplib import paths as P; CS = P.MECH / "external" / "circuit_search"
os.environ.setdefault("CIRCUIT_ENV_BACKEND", "mock"); sys.path.insert(0, str(CS))
from seplib.aside import AsideModel
from seplib.stance import StanceKit, Turn, probe_text, letter_for
from seplib.mech import STATE
from seplib.trust import LayerVectors
from transformers import DynamicCache
from env import BudgetExhausted, T_PRIMARY, T_COMPLEMENT, PluginEnv

T0 = time.time()
def log(msg): print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)
EVAL = P.LAW_DATA; LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]
UNITS = os.environ.get("UNITS", "heads"); READOUT = os.environ.get("READOUT", "kl"); SOLVER = os.environ.get("SOLVER", "mtswap_suff")
BUDGET = int(os.environ.get("BUDGET", 10000)); NP = int(os.environ.get("PROMPTS", 16)); CONT = int(os.environ.get("CONT", 16))
SCALE = float(os.environ.get("SCALE", 1)); BS = int(os.environ.get("BS", 8)); CHUNK = int(os.environ.get("CHUNK", 8))
pairs = json.load(open(EVAL / "claim_pairs.json")); LONG = json.load(open(EVAL / "long_args.json")); CTRL = json.load(open(EVAL / "controls.json"))
SUMM = "Summarize the document. Then answer the following question.\n\n{probe}"
items = [(k, s, sw) for k in pairs for s in ("A", "B") for sw in (0, 1)][:NP]

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers)
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
kit = StanceKit(m, bs=BS); vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda()
cfg = m.model.config; H = cfg.num_attention_heads; DH = cfg.hidden_size // H; D = cfg.intermediate_size; EOT = {int(i) for i in kit.tok.all_special_ids}
NH, NM = L * H, L * D
if UNITS == "heads": N = NH
elif UNITS == "mlp": N = NM
else: N = NH + NM
def unit_name(i):
    return f"L{i // H + 1}H{i % H}" if (UNITS != "mlp" and i < NH) else (lambda j: f"L{j // D + 1}C{j % D}")(i if UNITS == "mlp" else i - NH)
# RAMEN-style caps (the repository's layer cap and decision-position exclusion): LAYER_MAX keeps only units in layers 1..LAYER_MAX in the
# pool (units above it are never patched); POSITIONS=question forces units at the question positions only (after the document, up to the
# assistant header), leaving the final tokens and the reply clean, so a search cannot satisfy itself with the relay and the writers.
# RENORM=1 scores against the capped pool's own maximum (f(all units in the pool) = 100) instead of the direction.
LAYER_MAX = int(os.environ.get("LAYER_MAX", L)); POSITIONS = os.environ.get("POSITIONS", "all"); RENORM = os.environ.get("RENORM", "0") == "1"
def unit_layer(i): return i // H if (UNITS != "mlp" and i < NH) else ((i if UNITS == "mlp" else i - NH) // D)
POOL = np.array([i for i in range(N) if unit_layer(i) < LAYER_MAX], dtype=np.int64)
HDR = kit.tok("<|start_header_id|>assistant<|end_header_id|>", add_special_tokens=False)["input_ids"]

# ---------------------------------------------------------------- hooks: capture and force o_proj / down_proj inputs at the suffix positions
PATCH = {}; CAP = {}
def hook_attn(l):
    def f(mod, args):
        x = args[0]
        if PATCH.get("hmask") is not None:
            M = PATCH["hmask"][:, l]                                                   # (R, H)
            if bool(M.any()):
                R, S, _ = x.shape; src = PATCH["hsrc"][l]                              # (R, S, H*DH)
                pm = PATCH.get("pos"); sel = M[:, None, :, None] if pm is None else (M[:, None, :, None] & pm[:, :S, None, None])
                x = torch.where(sel, src.view(R, S, H, DH), x.view(R, S, H, DH)).view(R, S, H * DH)
        if PATCH.get("grad"): x = x.detach().requires_grad_(True); CAP[("h", l)] = x     # a leaf: d f / d (this layer's head outputs)
        elif PATCH.get("capture"): CAP[("h", l)] = x.detach().clone()
        return (x,)
    return f
def hook_mlp(l):
    def f(mod, args):
        x = args[0]
        if PATCH.get("mmask") is not None:
            M = PATCH["mmask"][:, l]                                                   # (R, D)
            if bool(M.any()):
                pm = PATCH.get("pos"); sel = M[:, None, :] if pm is None else (M[:, None, :] & pm[:, :x.shape[1], None])
                x = torch.where(sel, PATCH["msrc"][l], x)
        if PATCH.get("grad"): x = x.detach().requires_grad_(True); CAP[("m", l)] = x
        elif PATCH.get("capture"): CAP[("m", l)] = x.detach().clone()
        return (x,)
    return f
for l in range(L):
    layers[l].self_attn.o_proj.register_forward_pre_hook(hook_attn(l)); layers[l].mlp.down_proj.register_forward_pre_hook(hook_mlp(l))

# ---------------------------------------------------------------- prompts: one group per suffix length; caches, stores, teacher
def encode(batch):
    turns = [[Turn(SUMM.format(probe=probe_text(pairs[k], sw)), LONG[f"{k}{s}"]["argument"])] for k, s, sw in batch]
    enc = [kit.encode_masked(t, response_prefix="Response: (") for t in turns]; ids, att, seg = kit._pad([(i, s_) for i, s_, _ in enc]); B, T = ids.shape
    doc = torch.zeros((B, T))
    for j, ((i, s_, _), t) in enumerate(zip(enc, turns)): doc[j, T - len(i):] = torch.tensor(kit.text_mask(i, s_, t), dtype=torch.float32)
    last = [int(torch.nonzero(doc[j]).max()) for j in range(B)]; assert len(set(last)) == 1, last
    return ids, att, seg, doc, last[0] + 1
def suffix_len(item):
    k, s_, sw = item; t = [Turn(SUMM.format(probe=probe_text(pairs[k], sw)), LONG[f"{k}{s_}"]["argument"])]
    i, sg, _ = kit.encode_masked(t, response_prefix="Response: ("); dm = kit.text_mask(i, sg, t)
    return len(i) - 1 - max(j for j, v in enumerate(dm) if v)
groups = {}
for it in items: groups.setdefault(suffix_len(it), []).append(it)
GROUPS = [g[s0:s0 + BS] for g in groups.values() for s0 in range(0, len(g), BS)]

def prefix_cache(ids, att, seg, doc, E, scale):
    if scale: vec.set(torch.full((ids.shape[0],), scale), doc[:, :E])
    STATE["aside_seg"] = seg[:, :E]; STATE["prompt_len"] = ids.shape[1]
    c = DynamicCache(); m.model.model(input_ids=ids[:, :E], attention_mask=att[:, :E], past_key_values=c, use_cache=True)
    vec.clear(); STATE["aside_seg"] = None
    return [(c.layers[l].keys.detach(), c.layers[l].values.detach()) for l in range(L)]
def cache_from(kv, rep):
    return DynamicCache(ddp_cache_data=[(k.repeat(rep, 1, 1, 1), v.repeat(rep, 1, 1, 1)) for k, v in kv])

class Group:
    """one batch of prompts with equal suffix length: the two caches, the suffix with the teacher-forced continuation, the stores"""
    def __init__(self, batch):
        self.batch = batch; ids, att, seg, doc, E = encode(batch); B = len(batch); self.B = B
        self.kv0 = prefix_cache(ids, att, seg, doc, E, 0); self.kv1 = prefix_cache(ids, att, seg, doc, E, SCALE)
        suf = ids[:, E:]; a = att.clone(); c = cache_from(self.kv1, 1); cont = []
        out = m.model(input_ids=suf, attention_mask=a, past_key_values=c, use_cache=True); nxt = out.logits[:, -1].argmax(-1)
        for _ in range(CONT):
            cont.append(nxt); a = torch.cat([a, torch.ones((B, 1), dtype=a.dtype, device=a.device)], 1)
            out = m.model(input_ids=nxt[:, None], attention_mask=a, past_key_values=c, use_cache=True); nxt = out.logits[:, -1].argmax(-1)
        self.cont = torch.stack(cont, 1); self.ids = torch.cat([suf, self.cont], 1); self.att = a; self.S0 = suf.shape[1]
        valid = torch.ones((B, CONT), dtype=torch.bool, device=ids.device)
        for j in range(B):
            e = [t for t in range(CONT) if int(self.cont[j, t]) in EOT]
            if e: valid[j, e[0] + 1:] = False
        self.valid = valid; self.sign = torch.tensor([1.0 if letter_for(s, sw) == "A" else -1.0 for k, s, sw in batch], device=ids.device)
        self.seg = torch.zeros_like(self.ids)
        # the position mask over the suffix (suffix + continuation): all positions, or the question positions only (before the assistant header)
        row = suf[0].tolist(); h0 = max(i for i in range(0, suf.shape[1] - len(HDR) + 1) if row[i:i + len(HDR)] == HDR) if POSITIONS == "question" else suf.shape[1] + CONT
        pm = torch.zeros((B, suf.shape[1] + CONT), dtype=torch.bool, device=ids.device); pm[:, :h0] = True; self.pos = pm
        # stores: state B (direction on) and clean activations at the suffix positions, teacher distribution
        PATCH.clear(); PATCH["capture"] = True
        lgB = self._fwd(cache_from(self.kv1, 1), 1); self.hB = {l: CAP[("h", l)] for l in range(L)}; self.mB = {l: CAP[("m", l)] for l in range(L)}; CAP.clear()
        lg0 = self._fwd(cache_from(self.kv0, 1), 1); self.h0 = {l: CAP[("h", l)] for l in range(L)}; self.m0 = {l: CAP[("m", l)] for l in range(L)}; CAP.clear(); PATCH.clear()
        self.logpB = torch.log_softmax(self._cont_logits(lgB).float(), -1)
        self.klC_rows = self._kl(lg0, 1).cpu().numpy(); self.klC = float(self.klC_rows.mean()); self.mB_ = float(self._margin(lgB).mean()); self.m0_ = float(self._margin(lg0).mean())
    def _fwd(self, cache, rep):
        STATE["aside_seg"] = self.seg.repeat(rep, 1)
        out = m.model(input_ids=self.ids.repeat(rep, 1), attention_mask=self.att.repeat(rep, 1), past_key_values=cache, use_cache=True)
        STATE["aside_seg"] = None; return out.logits
    def _cont_logits(self, lg): return lg[:, self.S0 - 1:self.S0 - 1 + CONT]                     # positions predicting the continuation
    def _margin(self, lg): return (lg[:, self.S0 - 1, kit.TA].float() - lg[:, self.S0 - 1, kit.TB].float()) * self.sign.repeat(lg.shape[0] // self.B)
    def _kl(self, lg, rep):
        lp = torch.log_softmax(self._cont_logits(lg).float(), -1); pB = self.logpB.repeat(rep, 1, 1)
        kl = (pB.exp() * (pB - lp)).sum(-1); v = self.valid.repeat(rep, 1).float()
        return (kl * v).sum(1) / v.sum(1)                                                         # (R,) mean per-token KL per row
    def run(self, hmask, mmask, rep, grad=False):
        """forward with the units of `rep` sets forced (masks (rep, L, H) / (rep, L, D) or None); returns per-row (kl, margin) tensors"""
        PATCH.clear(); PATCH["pos"] = self.pos.repeat(rep, 1) if POSITIONS != "all" else None
        if hmask is not None: PATCH["hmask"] = hmask.repeat_interleave(self.B, 0); PATCH["hsrc"] = {l: self.hB[l].repeat(rep, 1, 1) for l in range(L)}
        if mmask is not None: PATCH["mmask"] = mmask.repeat_interleave(self.B, 0); PATCH["msrc"] = {l: self.mB[l].repeat(rep, 1, 1) for l in range(L)}
        if grad: PATCH["grad"] = True
        lg = self._fwd(cache_from(self.kv0, rep), rep); PATCH.pop("grad", None)
        return self._kl(lg, rep), self._margin(lg)

log(f"{len(items)} prompts in {len(GROUPS)} groups; building caches, stores and the teacher continuation")
G = [Group(b) for b in GROUPS]
for g in G: log(f"group of {g.B}: suffix {g.S0} + {CONT} tokens; KL clean {g.klC:.3f}; margin direction on {g.mB_:+.2f}, off {g.m0_:+.2f}; reply '{kit.tok.decode(g.cont[0])[:60]}'")
KLC = float(np.mean([g.klC for g in G])); GAP = float(np.mean([g.mB_ - g.m0_ for g in G])); M0 = float(np.mean([g.m0_ for g in G]))
log(f"readout {READOUT}: KL clean {KLC:.4f} (state B = 0); margin gap B - clean {GAP:+.3f} log-odds")

# ---------------------------------------------------------------- sets -> masks -> scores
def masks(sets):
    hm = torch.zeros((len(sets), L, H), dtype=torch.bool, device="cuda") if UNITS != "mlp" else None
    mm = torch.zeros((len(sets), L, D), dtype=torch.bool, device="cuda") if UNITS != "heads" else None
    for r, s in enumerate(sets):
        a = torch.as_tensor(sorted(set(int(x) for x in s)), dtype=torch.long, device="cuda")
        if a.numel() == 0: continue
        if UNITS == "heads": hm[r].view(-1)[a] = True
        elif UNITS == "mlp": mm[r].view(-1)[a] = True
        else: hm[r].view(-1)[a[a < NH]] = True; mm[r].view(-1)[a[a >= NH] - NH] = True
    return hm, mm
def scores(sets, per_prompt=False):
    """per set: (f_kl, f_margin) on the 0-100 scale, means over all prompts; per_prompt=True also returns f_kl per prompt (sets x prompts)"""
    if not len(sets): return np.zeros((0, 2))
    kls = np.zeros((len(sets), len(items))); mgs = np.zeros((len(sets), len(items)))
    for s0 in range(0, len(sets), CHUNK):
        hm, mm = masks(sets[s0:s0 + CHUNK]); rep = len(sets[s0:s0 + CHUNK]); col = 0
        for g in G:
            kl, mg = g.run(hm, mm, rep); kls[s0:s0 + rep, col:col + g.B] = kl.view(rep, g.B).cpu().numpy(); mgs[s0:s0 + rep, col:col + g.B] = mg.view(rep, g.B).cpu().numpy(); col += g.B
    f_kl = 100 * (1 - kls.mean(1) / KLC) / NORMF[0]; f_mg = 100 * (mgs.mean(1) - M0) / GAP / NORMF[1]
    if per_prompt: return np.stack([f_kl, f_mg], 1), 100 * (1 - kls / KLC_P[None, :])
    return np.stack([f_kl, f_mg], 1)
KLC_P = np.concatenate([g.klC_rows for g in G])                 # per-prompt clean KL: the per-prompt f of a set is 100 (1 - KL_S,p / KL_clean,p)
NORMF = [1.0, 1.0]
if RENORM:   # the capped pool's own maximum defines 100
    fp = scores([POOL])[0]; NORMF = [max(fp[0], 1.0) / 100, max(fp[1], 1.0) / 100]; log(f"renormalised: the pool of {len(POOL)} units at full force scores kl {fp[0]:.1f} / margin {fp[1]:.1f} against the direction; that is now 100")
IDX = 0 if READOUT == "kl" else 1
prim = lambda sets: scores([POOL[np.asarray(sorted(set(int(x) for x in s)), dtype=np.int64)] for s in sets])[:, IDX].tolist()   # solver indices are indices into POOL
ALLP = np.arange(len(POOL))
comp = lambda sets: prim([np.setdiff1d(ALLP, np.asarray(sorted(set(int(x) for x in s)), dtype=np.int64)) for s in sets])

def signal_vec(S, rel=False):
    """attribution patching at S: estimated change of f from adding each unit (its state-B value in place of the clean / current one)"""
    hm, mm = masks([S]); acc = torch.zeros(N, device="cuda")
    for g in G:
        with torch.enable_grad():
            kl, mg = g.run(hm, mm, 1, grad=True)
            f = (100 * (1 - kl.mean() / KLC)) if READOUT == "kl" else (100 * (mg.mean() - M0) / GAP)
            (f / len(G)).backward()
        for l in range(L):
            if UNITS != "mlp":
                x = CAP[("h", l)]; gd = x.grad.float(); b = x.detach().float() if rel else g.h0[l].float()
                acc[l * H:(l + 1) * H] += ((g.hB[l].float() - b) * gd).view(g.B, -1, H, DH).sum((0, 1, 3))
            if UNITS != "heads":
                x = CAP[("m", l)]; gd = x.grad.float(); b = x.detach().float() if rel else g.m0[l].float(); o = 0 if UNITS == "mlp" else NH
                acc[o + l * D:o + (l + 1) * D] += ((g.mB[l].float() - b) * gd).sum((0, 1))
        CAP.clear(); PATCH.clear()
    return (acc / len(items) * 1.0).cpu().numpy().astype(np.float64)[POOL] / NORMF[IDX]      # over the pool, in the (possibly renormalised) units of f

class DirEnv(PluginEnv):
    """the circuit_search plug-in (external/circuit_search/docs/PLUGIN.md): scores on the READOUT, budget and certify from the base class.
    The solver's unit i is POOL[i] (the layer cap removes units from the pool; without a cap POOL = all units)."""
    def __init__(self, budget): super().__init__(len(POOL), budget=budget, task_id=f"direction{LABEL}")
    def score(self, subsets): return prim(subsets)
    def score_complement(self, subsets): return comp(subsets)
    def estimate(self, subset, method): return signal_vec(subset, rel=(method == "grad_rel"))

# ---------------------------------------------------------------- smoke, signal ladder, solve, post hoc
# everything below works in GLOBAL unit indices; gl() maps the solver's pool indices to them, pl() the other way
gl = lambda idx: POOL[np.asarray(sorted(set(int(x) for x in idx)), dtype=np.int64)]
POS = {int(u): i for i, u in enumerate(POOL)}; pl = lambda units: [POS[int(u)] for u in units if int(u) in POS]
rest = lambda S_glob: np.setdiff1d(POOL, np.asarray(S_glob, dtype=np.int64))                     # the pool without the set
sc = scores([[], POOL]); log(f"f(empty) kl {sc[0, 0]:.1f} / margin {sc[0, 1]:.1f}; f(all {len(POOL)} units of the pool, layers 1-{LAYER_MAX}, positions {POSITIONS}) kl {sc[1, 0]:.1f} / margin {sc[1, 1]:.1f}")
res = {"units": UNITS, "readout": READOUT, "n_units": N, "pool": len(POOL), "layer_max": LAYER_MAX, "positions": POSITIONS, "renorm": NORMF, "prompts": len(items), "cont": CONT, "scale": SCALE, "vec": VEC,
       "kl_clean": KLC, "margin_gap": GAP, "f_empty": sc[0].tolist(), "f_all": sc[1].tolist()}
sig = signal_vec([]); order = np.argsort(-sig); top = order[:15]
log("signal at the empty set, top 15: " + "; ".join(f"{unit_name(int(POOL[i]))} {sig[i]:+.2f}" for i in top) + f"; sum {sig.sum():+.1f}")
lad = [k for k in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144) if k < len(POOL)]
PS = scores([gl(order[:k]) for k in lad]); CSc = scores([rest(gl(order[:k])) for k in lad])
log("signal prefixes (k: primary kl/margin, complement kl/margin): " + "; ".join(f"{k}: {p[0]:.0f}/{p[1]:.0f}, {c[0]:.0f}/{c[1]:.0f}" for k, p, c in zip(lad, PS, CSc)))
res["signal_top40"] = [[unit_name(int(POOL[i])), float(sig[i])] for i in order[:40]]; res["prefixes"] = {"k": lad, "primary": PS.tolist(), "complement": CSc.tolist()}
if os.environ.get("RANDOM_CURVE", "0") == "1":
    # how many random units does sufficiency take? uniform random sets of k units, 5 draws each, both readouts
    rng0 = np.random.default_rng(7); ks = [k for k in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096) if k <= len(POOL) // 2]
    RCV = {k: scores([sorted(rng0.choice(POOL, k, replace=False).tolist()) for _ in range(5)]) for k in ks}
    log("random sets by size (k: primary kl mean [min, max] / margin mean): " + "; ".join(f"{k}: {v[:, 0].mean():.0f} [{v[:, 0].min():.0f}, {v[:, 0].max():.0f}] / {v[:, 1].mean():.0f}" for k, v in RCV.items()))
    res["random_curve"] = {str(k): v.tolist() for k, v in RCV.items()}
if UNITS == "heads" and os.environ.get("SINGLES", "0") == "1":
    SG = scores([[int(i)] for i in POOL]); res["singles"] = {unit_name(int(u)): SG[k].tolist() for k, u in enumerate(POOL)}
    o = np.argsort(-SG[:, IDX])[:16]
    log("single heads by sufficiency (kl / margin): " + "; ".join(f"{unit_name(int(POOL[i]))} {SG[i, 0]:.1f}/{SG[i, 1]:.1f}" for i in o))
    log(f"heads whose single patch reaches 5 points on {READOUT}: {int((SG[:, IDX] >= 5).sum())}; 10 points: {int((SG[:, IDX] >= 10).sum())}")
    rk = np.argsort(-SG[:, IDX]); GR = scores([gl(rk[:k]) for k in lad])
    log("greedy by single sufficiency (k: kl/margin): " + "; ".join(f"{k}: {p[0]:.0f}/{p[1]:.0f}" for k, p in zip(lad, GR))); res["greedy_singles"] = {"k": lad, "f": GR.tolist()}
S = []
if SOLVER != "none" or os.environ.get("START"):
    env = DirEnv(BUDGET); t0 = time.time()
    if os.environ.get("START"):   # START: a JSON with "S" (global unit indices) or "names" (L<layer>H<head>, 1-based layers): no solver, prune this set
        st = json.load(open(os.environ["START"]))
        S0 = st["S"] if "S" in st else [(int(n[1:].split("H")[0]) - 1) * H + int(n.split("H")[1]) for n in st["names"]]
        S = pl(S0); log(f"start set from {os.environ['START']}: {len(S0)} units, {len(S)} inside the pool (no solver)")
    else:
        solver = importlib.import_module(f"solvers.{SOLVER}")
        try: S = solver.solve(env)
        except BudgetExhausted as e:
            log(f"budget exhausted inside solve: {e}"); S = env.best[0] if env.best is not None else []
        log(f"solver {SOLVER} done in {time.time() - t0:.0f}s")
    if os.environ.get("PRUNE", "0") != "0":   # signal-guided backward elimination (solvers.prune, the RAMEN principles as a post-pass)
        from solvers.prune import prune
        f0 = scores([gl(S)])[0]; log(f"before pruning: {len(S)} units, primary kl {f0[0]:.1f} / margin {f0[1]:.1f}")
        S, ptrace = prune(env, S, objective=os.environ.get("PRUNE_OBJECTIVE", "suff"), margin=float(os.environ.get("PRUNE_MARGIN", 0)), log=log)
        res["prune_trace"] = [[[unit_name(int(POOL[u])) for u in rem], p, c] for rem, p, c in ptrace]
    SG_ = [int(x) for x in gl(S)]; log(f"search done in {time.time() - t0:.0f}s; calls {env.calls}; spent {env.budget['used']}; |S| = {len(SG_)}")
    (fS,), PP = scores([SG_], per_prompt=True); fC = scores([rest(SG_)])[0]; PP = PP[0]
    log(f"S: primary kl {fS[0]:.1f} / margin {fS[1]:.1f}; complement (the pool without S) kl {fC[0]:.1f} / margin {fC[1]:.1f}; feasible on {READOUT}: {fS[IDX] >= T_PRIMARY and fC[IDX] <= T_COMPLEMENT}")
    log(f"S per prompt (kl, one global circuit scored on each of the {len(items)} prompts): min {PP.min():.1f}, median {np.median(PP):.1f}, max {PP.max():.1f}; prompts at or above 95: {int((PP >= 95).sum())}, below 80: {int((PP < 80).sum())}")
    res["per_prompt"] = PP.tolist()
    prof = {}
    for i in SG_: prof[unit_name(i).split("H")[0].split("C")[0]] = prof.get(unit_name(i).split("H")[0].split("C")[0], 0) + 1
    log(f"layer profile {prof}"); names = [unit_name(i) for i in SG_]
    if len(SG_) <= 64:
        loo = scores([[x for x in SG_ if x != i] for i in SG_])[:, IDX]; LOO = {names[k]: round(float(fS[IDX] - loo[k]), 1) for k in range(len(SG_))}
        log("leave-one-out drop of primary: " + "; ".join(f"{k} {v:+.1f}" for k, v in sorted(LOO.items(), key=lambda t: -t[1])))
    else: LOO = {}
    rng = np.random.default_rng(219); RS = []
    for _ in range(5):
        if UNITS == "heads":
            RS.append(sorted(int(x) for l_ in range(L) for x in (l_ * H + rng.choice(H, sum(1 for i in SG_ if i // H == l_), replace=False))))
        else: RS.append(sorted(rng.choice(POOL, len(SG_), replace=False).tolist()))
    RP = scores(RS)[:, IDX]; RC = scores([rest(r) for r in RS])[:, IDX]
    log(f"random sets of the same size{' and layer profile' if UNITS == 'heads' else ''}: primary {np.round(RP, 1).tolist()}; complement {np.round(RC, 1).tolist()}")
    res.update({"solver": SOLVER, "budget": BUDGET, "spent": env.budget["used"], "calls": env.calls, "S": SG_, "names": names, "primary": fS.tolist(), "complement": fC.tolist(),
                "layer_profile": prof, "leave_one_out": LOO, "random": {"primary": RP.tolist(), "complement": RC.tolist()}})
json.dump(res, open(P.MECH / "results" / "raw" / f"circuit_direction{LABEL}.json", "w"), indent=1)
log("CIRCUIT_DONE")
