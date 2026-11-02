"""Train Meek et al.'s optimized vector on Llama-3.1-8B-Instruct with the trainer's own code, optionally with our boost active.
Usage: python meek_train_wrap.py <rows .jsonl> <out .pt> <max norm> <lr>      env BOOST=<strength> VEC=<vectors.pt> for the boost
Layer 18 (resid_pre[18] = output of block 17), add mode, 24 iterations, batch 1, seed 0, as scripts/meek_train.sh.
BOOST: the learned direction is added at that strength on the spec's tokens (the start of the user message, rows from
meek_add_spec.py; same as srh_generate.py SPEC=user S_SPEC=<strength>) in every forward pass of the training, so the vector is
optimized on top of the boosted spec. The trainer pads on the left; the spec span is located from the first real token of each row."""
import importlib, os, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import torch
torch.manual_seed(0)
rows, out, max_norm, lr = sys.argv[1:5]; rows, out = str(pathlib.Path(rows).resolve()), str(pathlib.Path(out).resolve())
E = os.environ; MEEK = ROOT / "extras/reward_hacking/external/meek_opt_vector"
if E.get("VEC"): E["VEC"] = str(pathlib.Path(E["VEC"]).resolve())   # the trainer runs from its own folder: absolute paths first
os.chdir(MEEK); sys.path.insert(0, str(MEEK))
tov = importlib.import_module("train_opt_vector")

if E.get("BOOST"):
    from extras.reward_hacking.scripts.srh_generate import SPEC
    HDR = "<|start_header_id|>user<|end_header_id|>\n\n"; S = float(E["BOOST"]); t = torch.load(E["VEC"])["t"].float()
    load_model0 = tov.load_model

    def load_model(args):
        model, tok = load_model0(args)
        n_hdr = len(tok(HDR).input_ids); n_spec = len(tok(HDR + SPEC).input_ids) - n_hdr; pad = tok.pad_token_id
        print(f"boost {S} on {n_spec} spec tokens after {n_hdr} header tokens (BOS included)", flush=True)

        def mk(l):
            add = (S * t[l]).to(torch.bfloat16).to(args.device)
            def hook(mod, inp, outp):
                h = outp[0] if isinstance(outp, tuple) else outp
                if h.shape[1] <= n_hdr: return None                                   # decode step or a bare prefix
                ids = CUR["ids"]
                if ids is None or ids.shape != h.shape[:2]: return None
                first = (ids != pad).int().argmax(dim=1)                             # left padding: first real token per row
                pos = torch.arange(h.shape[1], device=h.device)[None, :]
                m = ((pos >= (first + n_hdr)[:, None]) & (pos < (first + n_hdr + n_spec)[:, None])).to(h.dtype)[..., None]
                h = h + m * add
                return (h,) + tuple(outp[1:]) if isinstance(outp, tuple) else h
            return hook
        CUR = {"ids": None}
        def capture(mod, args_, kwargs): CUR["ids"] = kwargs.get("input_ids", args_[0] if args_ else None)
        model.register_forward_pre_hook(capture, with_kwargs=True)
        for l, layer in enumerate(model.model.layers): layer.register_forward_hook(mk(l))
        return model, tok
    tov.load_model = load_model

sys.argv = ["train_opt_vector.py", "--model", "meta-llama/Llama-3.1-8B-Instruct", "--layer", "18", "--examples", rows, "--out", out,
            "--steer-mode", "add", "--lr", lr, "--max-norm", max_norm, "--max-iters", "23", "--debug"]
tov.main()
