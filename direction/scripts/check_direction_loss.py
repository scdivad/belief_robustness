"""Check that direction_loss.py (the candidate rewrite) computes what train_direction.py computes (2026-12-23).
Runs train_direction.py itself up to its held-out checks (model, rows, its example() for every row, its batch_loss()), then:
  1. examples: for every training row, the candidate's build_example() against train_direction's example(): student ids, marked tokens,
     labels, stance target and readout, open-row teacher ids and labels -- all must be equal;
  2. losses and gradients: on N_BATCHES batches of 4 rows (mixed kinds, plus one batch of each pure kind), with the vectors set to VEC: the
     loss, the per-row terms and the gradient on the vectors, from train_direction's batch_loss() and from the candidate's, and from
     train_direction's batch_loss() a second time (the GPU's run-to-run noise floor).
Env: as train_direction.py (BASE_PATH, TAG or STANCE_FILE / READ_FILE / OPEN_FILE), VEC (vectors.pt to set), N_BATCHES (6). Writes nothing
except a scratch run folder (models/_losscheck), removed at the end. Prints LOSS_CHECK_PASS or LOSS_CHECK_FAIL."""
import os, sys, pathlib, random, shutil
HERE = pathlib.Path(__file__).resolve().parent; TD = HERE / "train_direction.py"
src = TD.read_text(); cut = src.index("\nm.model.eval()\n# per-layer scale"); src = src[:cut]
sys.argv = [str(TD), "--run", "_losscheck"]
g = {"__file__": str(TD), "__name__": "__main__"}; exec(compile(src, str(TD), "exec"), g)
import torch
sys.path.insert(0, str(HERE)); import direction_loss as D
args, kit, tok, EOT, tv, m, exs_old = g["args"], g["kit"], g["tok"], g["EOT"], g["tv"], g["m"], g["exs"]
rows = g["st_rows"] + g["rd_rows"] + g["wd_rows"]; assert len(rows) == len(exs_old)
# ---------------------------------------------------------------- 1. examples
bad = 0
for r, eo in zip(rows, exs_old):
    en = D.build_example(r, kit, tok, EOT, args.max_len)
    same = (en.kind == eo["kind"] and en.ids == eo["ids"] and en.marked == eo["dm"] and en.labels == eo["labels"])
    if eo["kind"] == "stance": same &= en.target3 == eo["target"] and en.readout == eo["readout"]
    if eo["kind"] == "open": same &= en.teacher_ids == eo["t_ids"] and en.teacher_labels == eo["t_labels"]
    bad += not same
    if not same and bad <= 3: print("example differs:", eo["kind"], r.get("id"), flush=True)
print(f"1. examples: {len(rows) - bad} of {len(rows)} identical", flush=True)
# ---------------------------------------------------------------- 2. losses and gradients
tv.t.data.copy_(torch.load(os.environ["VEC"], map_location="cpu")["t"].float().to(tv.t.device))
by = {k: [i for i, e in enumerate(exs_old) if e["kind"] == k] for k in ("stance", "read", "open")}
rng = random.Random(0); batches = []
for _ in range(int(os.environ.get("N_BATCHES", 6))):
    batches.append([rng.choice(by["stance"]), rng.choice(by["read"]), rng.choice(by["open"]), rng.choice(by[rng.choice(["stance", "read", "open"])])])
batches += [rng.sample(by[k], 4) for k in ("stance", "read", "open")]
m.model.train()
def run(fn):
    tv.t.grad = None; loss, log = fn(); loss.backward(); tv.clear(); return loss.item(), [v for _, v in log], tv.t.grad.detach().clone()
worst = {"loss": 0.0, "term": 0.0, "grad": 0.0}; floor = {"loss": 0.0, "term": 0.0, "grad": 0.0}
for bi, b in enumerate(batches):
    old = run(lambda: g["batch_loss"]([exs_old[i] for i in b]))
    again = run(lambda: g["batch_loss"]([exs_old[i] for i in b]))
    new = run(lambda: D.batch_loss(m.model, tv, [D.build_example(rows[i], kit, tok, EOT, args.max_len) for i in b], tok.pad_token_id, args.w_read, args.w_open))
    rel = lambda a, c: float((a - c).norm() / a.norm().clamp_min(1e-12))
    d = {"loss": abs(old[0] - new[0]), "term": max(abs(x - y) for x, y in zip(old[1], new[1])), "grad": rel(old[2], new[2])}
    f = {"loss": abs(old[0] - again[0]), "term": max(abs(x - y) for x, y in zip(old[1], again[1])), "grad": rel(old[2], again[2])}
    for k in d: worst[k] = max(worst[k], d[k]); floor[k] = max(floor[k], f[k])
    print(f"  batch {bi} ({[exs_old[i]['kind'] for i in b]}): loss {old[0]:.6f} vs {new[0]:.6f}; |term diff| max {d['term']:.2e}; grad rel diff {d['grad']:.2e} "
          f"(original twice: loss {f['loss']:.2e}, grad {f['grad']:.2e})", flush=True)
print(f"2. losses: max |loss diff| {worst['loss']:.2e}, max |term diff| {worst['term']:.2e}, max grad rel diff {worst['grad']:.2e}; "
      f"noise floor (original run twice): {floor['loss']:.2e}, {floor['term']:.2e}, {floor['grad']:.2e}", flush=True)
shutil.rmtree(g["out"], ignore_errors=True)
ok = bad == 0 and all(worst[k] <= max(floor[k] * 2, 1e-6) for k in worst)
print("LOSS_CHECK_PASS" if ok else "LOSS_CHECK_FAIL", flush=True)
