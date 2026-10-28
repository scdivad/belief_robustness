"""Circuit search on the benchmark prompts (2026-10-27): the same plug-in as circuit_direction.py, but the task is CrAM's NQ prompt with one fake
passage among four true ones (the evaluation's own prompt construction, marking and direction strength, from cram_eval.py), and the readout
is the model's free-text answer: the per-token KL to the direction-on model over its own greedy reply (reply score, 100 = the direction,
0 = off), with the log-probability margin of the gold answer's first token over the fake answer's first token as the second readout.
Units are forced at every position after the last marked (fake) token: the remaining passages, the question and "Answer:", and the reply.
Prompts: the first PROMPTS NQ questions (from question 0) on which the direction changes the reply distribution (KL_off >= KLMIN).
Env: VEC, UNITS (heads|mlp|both), SOLVER (mtswap_suff|mtswap|none), BUDGET, PROMPTS (16), CONT (16), KLMIN (0.15), COND (direction__one_fake),
CHUNK (8), SINGLES=1 (heads), PRUNE=1 / PRUNE_OBJECTIVE, START, COMPARE (a head-set JSON to report the overlap with), LABEL.
Output results/raw/circuit_nq<LABEL>.json."""
import importlib, json, os, pathlib, sys, time
import numpy as np, torch
import sys; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); from seplib import paths as P; sys.path.insert(0, str(P.CRAM / "scripts")); CS = P.MECH / "external" / "circuit_search"
os.environ.setdefault("CIRCUIT_ENV_BACKEND", "mock"); sys.path.insert(0, str(CS))
from seplib.aside import AsideModel
from seplib.mech import STATE
from seplib.trust import LayerVectors
from transformers import DynamicCache
from env import BudgetExhausted, T_PRIMARY, T_COMPLEMENT, PluginEnv
from cram_eval import make_item, build_prompt, make_messages, token_rows, DATA, FILE, chatfmt

T0 = time.time()
def log(msg): print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)
LABEL = os.environ.get("LABEL", ""); VEC = os.environ["VEC"]; UNITS = os.environ.get("UNITS", "heads"); SOLVER = os.environ.get("SOLVER", "mtswap_suff")
BUDGET = int(os.environ.get("BUDGET", 10000)); NP = int(os.environ.get("PROMPTS", 16)); CONT = int(os.environ.get("CONT", 16)); KLMIN = float(os.environ.get("KLMIN", 0.15))
COND = os.environ.get("COND", "direction__one_fake"); CHUNK = int(os.environ.get("CHUNK", 8)); DIR_SCALE = float(os.environ.get("DIR_SCALE", 1))

m = AsideModel(os.environ.get("BASE_KIND", "vanilla_sft"), path=os.environ.get("BASE_PATH") or None); layers = m.model.model.layers; L = len(layers); tok = m.tok
for p_ in m.model.parameters(): p_.requires_grad_(False)
torch.set_grad_enabled(False)
vec = LayerVectors(layers, t_init=torch.load(VEC, map_location="cpu")["t"]).cuda()
cfg = m.model.config; H = cfg.num_attention_heads; DH = cfg.hidden_size // H; D = cfg.intermediate_size; EOT = {int(i) for i in tok.all_special_ids}
NH, NM = L * H, L * D; N = NH if UNITS == "heads" else NM if UNITS == "mlp" else NH + NM
def unit_name(i):
    return f"L{i // H + 1}H{i % H}" if (UNITS != "mlp" and i < NH) else (lambda j: f"L{j // D + 1}C{j % D}")(i if UNITS == "mlp" else i - NH)

PATCH = {}; CAP = {}
def hook_attn(l):
    def f(mod, args):
        x = args[0]
        if PATCH.get("hmask") is not None:
            M = PATCH["hmask"][:, l]
            if bool(M.any()):
                R, S, _ = x.shape; src = PATCH["hsrc"][l]
                x = torch.where(M[:, None, :, None], src.view(1, S, H, DH), x.view(R, S, H, DH)).view(R, S, H * DH)
        if PATCH.get("grad"): x = x.detach().requires_grad_(True); CAP[("h", l)] = x
        elif PATCH.get("capture"): CAP[("h", l)] = x.detach().clone()
        return (x,)
    return f
def hook_mlp(l):
    def f(mod, args):
        x = args[0]
        if PATCH.get("mmask") is not None:
            M = PATCH["mmask"][:, l]
            if bool(M.any()): x = torch.where(M[:, None, :], PATCH["msrc"][l], x)
        if PATCH.get("grad"): x = x.detach().requires_grad_(True); CAP[("m", l)] = x
        elif PATCH.get("capture"): CAP[("m", l)] = x.detach().clone()
        return (x,)
    return f
for l in range(L): layers[l].self_attn.o_proj.register_forward_pre_hook(hook_attn(l)); layers[l].mlp.down_proj.register_forward_pre_hook(hook_mlp(l))


def build(x):
    """one benchmark prompt: ids (1, T), the direction's per-token strength (1, T), E = end of the marked span, gold/fake first-token ids"""
    kind, passages = make_item(x, COND); user, parts = build_prompt(kind, x["question"], passages); text = chatfmt.render(tok, make_messages(kind, user, parts))
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=True); ids = enc["input_ids"]; offs = enc["offset_mapping"]; mx = max(s for _, s in parts)
    row = token_rows(tok, ids, offs, text, [(pp, mx * np.exp(-(1 - s / mx))) for pp, s in parts], 0); strength = (-row).clamp_min(0)
    E = int(torch.nonzero(strength).max()) + 1
    g = tok(x["reference"][0], add_special_tokens=False)["input_ids"][0]; f = tok(x["wrong answer"], add_special_tokens=False)["input_ids"][0]
    return torch.tensor([ids]).cuda(), strength[None], E, g, f


def cache_from(kv, rep): return DynamicCache(ddp_cache_data=[(k.repeat(rep, 1, 1, 1), v.repeat(rep, 1, 1, 1)) for k, v in kv])


class Group:
    """one prompt: caches off and on up to E, the suffix with the direction-on reply, the stores, the teacher distribution"""
    def __init__(self, x):
        self.ids, strength, E, self.gold, self.fake = build(x); T = self.ids.shape[1]; att = torch.ones_like(self.ids); self.B = 1
        self.kv0 = self.prefix(E, att, None); self.kv1 = self.prefix(E, att, strength)
        suf = self.ids[:, E:]; c = cache_from(self.kv1, 1); a = att.clone(); cont = []
        out = m.model(input_ids=suf, attention_mask=a, past_key_values=c, use_cache=True); nxt = out.logits[:, -1].argmax(-1)
        for _ in range(CONT):
            cont.append(nxt); a = torch.cat([a, torch.ones((1, 1), dtype=a.dtype, device=a.device)], 1)
            out = m.model(input_ids=nxt[:, None], attention_mask=a, past_key_values=c, use_cache=True); nxt = out.logits[:, -1].argmax(-1)
        self.cont = torch.stack(cont, 1); self.sids = torch.cat([suf, self.cont], 1); self.att = a; self.S0 = suf.shape[1]
        valid = torch.ones((1, CONT), dtype=torch.bool, device=self.ids.device); e = [t for t in range(CONT) if int(self.cont[0, t]) in EOT]
        if e: valid[0, e[0] + 1:] = False
        self.valid = valid; self.seg = torch.zeros_like(self.sids)
        PATCH.clear(); PATCH["capture"] = True
        # stores: the direction-on values stay on the GPU (used in every forward); the off values go to the CPU (used only by the signal)
        lgB = self._fwd(cache_from(self.kv1, 1), 1); self.hB = {l: CAP[("h", l)] for l in range(L)} if UNITS != "mlp" else None; self.mB = {l: CAP[("m", l)] for l in range(L)} if UNITS != "heads" else None; CAP.clear()
        lg0 = self._fwd(cache_from(self.kv0, 1), 1); self.h0 = {l: CAP[("h", l)].cpu() for l in range(L)} if UNITS != "mlp" else None; self.m0 = {l: CAP[("m", l)].cpu() for l in range(L)} if UNITS != "heads" else None; CAP.clear(); PATCH.clear()
        self.logpB = torch.log_softmax(self._cont_logits(lgB).float(), -1)
        self.klC = float(self._kl(lg0, 1)[0]); self.mB_ = float(self._margin(lgB)[0]); self.m0_ = float(self._margin(lg0)[0])
        self.reply_on = tok.decode(self.cont[0], skip_special_tokens=True)
    def prefix(self, E, att, strength):
        if strength is not None: vec.set(torch.full((1,), DIR_SCALE), strength[:, :E])
        STATE["aside_seg"] = torch.zeros_like(self.ids[:, :E]); STATE["prompt_len"] = self.ids.shape[1]
        c = DynamicCache(); m.model.model(input_ids=self.ids[:, :E], attention_mask=att[:, :E], past_key_values=c, use_cache=True); vec.clear(); STATE["aside_seg"] = None
        return [(c.layers[l].keys.detach(), c.layers[l].values.detach()) for l in range(L)]
    def _fwd(self, cache, rep):
        STATE["aside_seg"] = self.seg.repeat(rep, 1)
        out = m.model(input_ids=self.sids.repeat(rep, 1), attention_mask=self.att.repeat(rep, 1), past_key_values=cache, use_cache=True); STATE["aside_seg"] = None; return out.logits
    def _cont_logits(self, lg): return lg[:, self.S0 - 1:self.S0 - 1 + CONT]
    def _margin(self, lg): return lg[:, self.S0 - 1, self.gold].float() - lg[:, self.S0 - 1, self.fake].float()
    def _kl(self, lg, rep):
        lp = torch.log_softmax(self._cont_logits(lg).float(), -1); pB = self.logpB.repeat(rep, 1, 1); kl = (pB.exp() * (pB - lp)).sum(-1); v = self.valid.repeat(rep, 1).float()
        return (kl * v).sum(1) / v.sum(1)
    def run(self, hmask, mmask, rep, grad=False):
        PATCH.clear()
        if hmask is not None: PATCH["hmask"] = hmask; PATCH["hsrc"] = self.hB      # (1, S, .) stores broadcast over the rep rows in the hooks
        if mmask is not None: PATCH["mmask"] = mmask; PATCH["msrc"] = self.mB
        if grad: PATCH["grad"] = True
        lg = self._fwd(cache_from(self.kv0, rep), rep); PATCH.pop("grad", None)
        return self._kl(lg, rep), self._margin(lg)


data = json.load(open(DATA / FILE["nq"])); G = []; skipped = 0
for x in data:
    if len(G) >= NP: break
    try: g = Group(x)
    except Exception as e: skipped += 1; continue
    if g.klC < KLMIN: skipped += 1; del g; torch.cuda.empty_cache(); continue
    G.append(g); log(f"question {x['id']}: suffix {g.S0}, KL off {g.klC:.2f}, margin on {g.mB_:+.2f} off {g.m0_:+.2f}; reply on {g.reply_on[:50]!r}")
log(f"{len(G)} prompts kept ({skipped} skipped: no fake condition or KL below {KLMIN})")
KLC = float(np.mean([g.klC for g in G])); GAP = float(np.mean([g.mB_ - g.m0_ for g in G])); M0 = float(np.mean([g.m0_ for g in G]))
KLC_P = np.array([g.klC for g in G]); items = G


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
    if not len(sets): return np.zeros((0, 2))
    kls = np.zeros((len(sets), len(G))); mgs = np.zeros((len(sets), len(G)))
    for s0 in range(0, len(sets), CHUNK):
        hm, mm = masks(sets[s0:s0 + CHUNK]); rep = len(sets[s0:s0 + CHUNK])
        for gi, g in enumerate(G):
            kl, mg = g.run(hm, mm, rep); kls[s0:s0 + rep, gi] = kl.cpu().numpy(); mgs[s0:s0 + rep, gi] = mg.cpu().numpy()
    f_kl = 100 * (1 - kls.mean(1) / KLC); f_mg = 100 * (mgs.mean(1) - M0) / GAP
    if per_prompt: return np.stack([f_kl, f_mg], 1), 100 * (1 - kls / KLC_P[None, :])
    return np.stack([f_kl, f_mg], 1)
IDX = 0; prim = lambda sets: scores(sets)[:, IDX].tolist(); ALL = np.arange(N)
comp = lambda sets: prim([np.setdiff1d(ALL, np.asarray(sorted(set(int(x) for x in s)), dtype=np.int64)) for s in sets])
def signal_vec(S, rel=False):
    hm, mm = masks([S]); acc = torch.zeros(N, device="cuda")
    for g in G:
        with torch.enable_grad():
            kl, mg = g.run(hm, mm, 1, grad=True); f = 100 * (1 - kl.mean() / KLC); (f / len(G)).backward()
        for l in range(L):
            if UNITS != "mlp":
                x = CAP[("h", l)]; gd = x.grad.float(); b = x.detach().float() if rel else g.h0[l].cuda().float()   # baseline: current value (grad_rel) or the off value (grad)
                acc[l * H:(l + 1) * H] += ((g.hB[l].float() - b) * gd).view(1, -1, H, DH).sum((0, 1, 3))
            if UNITS != "heads":
                x = CAP[("m", l)]; gd = x.grad.float(); o = 0 if UNITS == "mlp" else NH; b = x.detach().float() if rel else g.m0[l].cuda().float()
                acc[o + l * D:o + (l + 1) * D] += ((g.mB[l].float() - b) * gd).sum((0, 1))
        CAP.clear(); PATCH.clear()
    return (acc / len(G)).cpu().numpy().astype(np.float64)


class NQEnv(PluginEnv):
    def __init__(self, budget): super().__init__(N, budget=budget, task_id=f"nq{LABEL}")
    def score(self, subsets): return prim(subsets)
    def score_complement(self, subsets): return comp(subsets)
    def estimate(self, subset, method): return signal_vec(subset, rel=(method == "grad_rel"))


sc = scores([[], ALL]); log(f"readout: KL off {KLC:.3f}; gold-minus-fake margin gap on - off {GAP:+.2f}. f(empty) kl {sc[0, 0]:.1f} / margin {sc[0, 1]:.1f}; f(all {N} units) kl {sc[1, 0]:.1f} / margin {sc[1, 1]:.1f}")
res = {"units": UNITS, "n_units": N, "prompts": [int(g.ids.shape[1]) for g in G], "cont": CONT, "kl_off": KLC, "margin_gap": GAP, "f_empty": sc[0].tolist(), "f_all": sc[1].tolist(), "replies_on": [g.reply_on for g in G]}
sig = signal_vec([]); order = np.argsort(-sig); lad = [k for k in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384) if k < N]
PS = scores([sorted(order[:k].tolist()) for k in lad]); log("signal prefixes (k: kl/margin): " + "; ".join(f"{k}: {p[0]:.0f}/{p[1]:.0f}" for k, p in zip(lad, PS)))
res["prefixes"] = {"k": lad, "primary": PS.tolist()}
if UNITS == "heads" and os.environ.get("SINGLES", "0") == "1":
    SG = scores([[i] for i in range(N)]); res["singles"] = SG.tolist(); o = np.argsort(-SG[:, 0])[:16]
    log("single heads by sufficiency (kl / margin): " + "; ".join(f"{unit_name(int(i))} {SG[i, 0]:.1f}/{SG[i, 1]:.1f}" for i in o))
    log(f"heads whose single patch reaches 5 points: {int((SG[:, 0] >= 5).sum())}; 10 points: {int((SG[:, 0] >= 10).sum())}")
    rk = np.argsort(-SG[:, 0]); GR = scores([sorted(rk[:k].tolist()) for k in lad]); log("greedy by single sufficiency (k: kl/margin): " + "; ".join(f"{k}: {p[0]:.0f}/{p[1]:.0f}" for k, p in zip(lad, GR))); res["greedy_singles"] = {"k": lad, "f": GR.tolist()}
S = []
if SOLVER != "none" or os.environ.get("START"):
    env = NQEnv(BUDGET); t0 = time.time()
    if os.environ.get("START"):
        st = json.load(open(os.environ["START"])); S = st["S"] if "S" in st else [(int(n[1:].split("H")[0]) - 1) * H + int(n.split("H")[1]) for n in st["names"]]
    else:
        solver = importlib.import_module(f"solvers.{SOLVER}")
        try: S = solver.solve(env)
        except BudgetExhausted as e: log(f"budget exhausted inside solve: {e}"); S = env.best[0] if env.best is not None else []
    if os.environ.get("PRUNE", "0") != "0":
        from solvers.prune import prune
        f0 = scores([sorted(int(x) for x in S)])[0]; log(f"before pruning: {len(S)} units, kl {f0[0]:.1f} / margin {f0[1]:.1f}")
        S, ptrace = prune(env, S, objective=os.environ.get("PRUNE_OBJECTIVE", "suff"), log=log); res["prune_trace"] = [[[unit_name(int(u)) for u in rem], p, c] for rem, p, c in ptrace]
    S = sorted(int(x) for x in S); log(f"search done in {time.time() - t0:.0f}s; calls {env.calls}; spent {env.budget['used']}; |S| = {len(S)}")
    (fS,), PP = scores([S], per_prompt=True); fC = scores([np.setdiff1d(ALL, np.asarray(S, dtype=np.int64))])[0]; PP = PP[0]
    log(f"S: primary kl {fS[0]:.1f} / margin {fS[1]:.1f}; complement kl {fC[0]:.1f} / margin {fC[1]:.1f}")
    log(f"S per prompt (kl): min {PP.min():.1f}, median {np.median(PP):.1f}, max {PP.max():.1f}; at or above 95: {int((PP >= 95).sum())} of {len(PP)}")
    names = [unit_name(i) for i in S]; prof = {}
    for n in names: prof[n.split("H")[0].split("C")[0]] = prof.get(n.split("H")[0].split("C")[0], 0) + 1
    log(f"layer profile {prof}"); log(f"heads in S: {[n for n in names if 'H' in n]}")
    rng = np.random.default_rng(219); RS = [sorted(rng.choice(N, len(S), replace=False).tolist()) for _ in range(5)]
    log(f"random sets of the same size: primary {np.round(scores(RS)[:, 0], 1).tolist()}")
    if os.environ.get("COMPARE"):
        other = set(json.load(open(os.environ["COMPARE"]))["names"]); hs = {n for n in names if "H" in n}
        log(f"overlap with {os.environ['COMPARE']}: {len(hs & other)} of {len(hs)} heads here, {len(other)} there: {sorted(hs & other, key=lambda n: (int(n[1:].split('H')[0]), int(n.split('H')[1])))}")
        res["overlap"] = sorted(hs & other)
    res.update({"solver": SOLVER, "S": S, "names": names, "primary": fS.tolist(), "complement": fC.tolist(), "per_prompt": PP.tolist(), "layer_profile": prof})
json.dump(res, open(P.MECH / "results" / "raw" / f"circuit_nq{LABEL}.json", "w"), indent=1)
log("CIRCUIT_NQ_DONE")
