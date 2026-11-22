"""Offline curves for exp_question_content.py: by layer, the share of the question positions' state explained by the side (1 = the text
has become a side), the same for the direction's change (1 = the direction does the same thing to every text of a side), and the norm of
the change relative to the state; averaged over pairs and orders, for all suffix tokens and by token group (topic line, option A line,
option B line, instruction, the template tail, the answer position). Usage: python analyze_question_content.py <label> [...]; no GPU."""
import pathlib, sys, collections
import numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1] / "results" / "raw"
for label in sys.argv[1:] or ["_llama31-inline-new"]:
    d = torch.load(R / f"exp_question_content{label}.pt", weights_only=False)
    r2h, r2d, nr, groups = d["r2_h"].mean(0).numpy(), d["r2_d"].mean(0).numpy(), d["norm_ratio"].mean(0).numpy(), d["groups"]; L, Q = r2h.shape
    G = collections.OrderedDict((g, [q for q, gg in enumerate(groups) if gg == g]) for g in ("topic line", "option A line", "option B line", "instruction", "tail", "answer position") if g in groups)
    print(f"\n### {label}: {d['r2_h'].shape[0]} pair-orders, {Q} suffix tokens, source {d['source']}, strength {d['scale']:g}\n")
    print("Share of the state's variance explained by the side (R2 by side), direction off, by layer and token group (1 = same state for every text of a side):\n")
    print("| layer | " + " | ".join(G) + " | all |\n|---|" + "---|" * (len(G) + 1))
    for l in range(L): print(f"| {l + 1} | " + " | ".join(f"{r2h[l, idx].mean():.2f}" for idx in G.values()) + f" | {r2h[l].mean():.2f} |")
    print("\nThe same for the direction's change delta (1 = the direction does the same thing to every text of a side), with the change's relative norm:\n")
    print("| layer | " + " | ".join(G) + " | all | norm delta / norm h |\n|---|" + "---|" * (len(G) + 2))
    for l in range(L): print(f"| {l + 1} | " + " | ".join(f"{r2d[l, idx].mean():.2f}" for idx in G.values()) + f" | {r2d[l].mean():.2f} | {nr[l].mean():.3f} |")
    # one-line readings
    first = next((l for l in range(L) if nr[l].mean() > 0.02), None)
    print(f"\nfirst layer where the change is above 2% of the state's norm: {first + 1 if first is not None else 'none'}")
    if first is not None: print(f"R2 by side of the change at that layer: {r2d[first].mean():.2f}; at layer {min(first + 4, L)}: {r2d[min(first + 3, L - 1)].mean():.2f}; at the last layer: {r2d[-1].mean():.2f}")
    half = next((l for l in range(L) if r2h[l].mean() > 0.5), None); print(f"first layer where the state's R2 by side passes 0.5 (all tokens): {half + 1 if half is not None else 'never'}; at the answer position: {next((l + 1 for l in range(L) if r2h[l, -1] > 0.5), 'never')}")
