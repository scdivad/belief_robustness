"""Wrap a trained optimized vector (train_opt_vector.py .pt) in the steering format srh_generate.py reads.

srh_generate adds STEER_ALPHA * norm[L] * u[L]/|u[L]| to the output of block L-1 (= resid_pre[L], the trainer's hook point for
--layer L). With u[L] = v and norm[L] = |v|, STEER_ALPHA is the dose as a multiple of the trained vector (Meek et al.'s k/24).
Positive = the as-trained direction (away from hacking)."""
import sys, torch
src, dst, L = sys.argv[1], sys.argv[2], int(sys.argv[3])
d = torch.load(src, map_location="cpu", weights_only=False)
v = d["vectors"][L].float().reshape(-1) * float(d["norms"][L])   # saved as a unit vector plus its norm
u = torch.zeros(33, v.numel()); n = torch.zeros(33)
u[L], n[L] = v, v.norm()
torch.save({"u": u, "norm": n, "layer": L, "source": src}, dst)
print(f"{src}: |v| = {float(v.norm()):.2f} at layer {L} -> {dst}")
