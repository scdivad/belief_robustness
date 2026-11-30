"""Row-type ablation summary: schedule check, training summary and the dev table of every arm.

Reads direction/results/models/<arm>/{schedule.json, config.json, train_log.jsonl, vectors.pt}, ablation_rowtypes/dev_heldout/<arm>.json
(ablation3/eval_dev.py) and ablation_rowtypes/qa/dev/<arm>/ (cram_eval.py; direction-free controls in qa/dev/ref). The benchmark
measures are those of ablation3/summarize.py (its bench() is reused unchanged), on NQ + TriviaQA dev rows pooled.
Writes ablation_rowtypes/results/{schedule_check.json, train_table.md, dev_table.md, dev.json}.
Usage: python ablation_rowtypes/summarize.py
"""
import importlib.util, json, pathlib, sys
import torch

HERE = pathlib.Path(__file__).resolve().parent; REPO = HERE.parent; RES = HERE / "results"; RES.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location("a3_summarize", REPO / "ablation3" / "summarize.py"); A3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(A3)
A3.ROOT = HERE   # bench() and dev_row() read <ROOT>/qa and <ROOT>/dev_heldout
MODELS = REPO / "direction" / "results" / "models"
ARMS = [("rt_full_s0", "full"), ("rt_no_read_s0", "no reading"), ("rt_no_open_s0", "no open"), ("rt_no_stance_s0", "no stance"),
        ("rt_stance_only_s0", "stance only"), ("rt_read_only_s0", "reading only"), ("rt_open_only_s0", "open only")]
EXTRA = [("a3_r3_o3_s0", "ablation 3's 1:3:3 (A6000)"), ("zero", "frozen model (zero vector)")]
f = A3.f1
g = lambda w: f"{w:g}"


def main():
    # 1. matched schedule: every arm must have the baseline's updates, rows and row order
    sch = {a: json.load(open(MODELS / a / "schedule.json")) for a, _ in ARMS}; base = sch[ARMS[0][0]]
    same = {a: all(s[k] == base[k] for k in ("steps", "rows", "rows_by_kind", "epoch_order_sha256")) for a, s in sch.items()}
    json.dump(dict(all_match=all(same.values()), steps=base["steps"], rows=base["rows"], rows_by_kind=base["rows_by_kind"],
                   epoch_order_sha256=base["epoch_order_sha256"], matches_baseline=same), open(RES / "schedule_check.json", "w"), indent=1)
    print("schedule: all arms match the baseline:", all(same.values()), same)
    if not all(same.values()): sys.exit("SCHEDULE MISMATCH: the arms are not matched, do not report them as such")

    # 2. training summary (the trainer's final check: 40 stance prompts, 48 held-out reading rows of which 36 are scored for the answer)
    T = ["| arm | stance:read:open | live rows | minutes | mean vector norm | max norm | final check: stance pull left % | reading KL | reading answer rate % |", "|---" * 9 + "|"]
    for a, lab in ARMS:
        c = json.load(open(MODELS / a / "config.json")); log = [json.loads(l) for l in open(MODELS / a / "train_log.jsonl")]
        chk = [r for r in log if "check" in r][-1]; last = [r for r in log if "step" in r][-1]; assert chk["check"] == last["step"] == base["steps"], a
        n = torch.load(MODELS / a / "vectors.pt")["t"].norm(dim=-1)
        w = {"stance": c["w_stance"], "read": c["w_read"], "open": c["w_open"]}; assert c["keep_zero_rows"], a
        live = sum(v for k, v in base["rows_by_kind"].items() if w[k] != 0)
        T.append(f"| {lab} | {g(w['stance'])}:{g(w['read'])}:{g(w['open'])} | {live:,} | {last['s'] / 60:.0f} | {n.mean():.3f} | {n.max():.3f} | "
                 f"{100 * chk['share_remaining']:.1f} | {chk['read_kl']:.4f} | {100 * chk['read_hit']:.1f} |")
    (RES / "train_table.md").write_text("\n".join(T) + "\n"); print("\n".join(T), "\n")

    # 3. dev table
    dev = {a: A3.dev_row(a) for a, _ in ARMS + EXTRA}
    json.dump(dev, open(RES / "dev.json", "w"), indent=1)
    cols = [("stance_share_remaining", "stance pull left % ↓", 1), ("read_hit", "reading ans. incl. % ↑", 1), ("read_kl", "reading KL ↓", 3),
            ("open_kl", "open KL ↓", 3), ("open_fake_incl", "open fake incl. % ↓", 1), ("open_gold_incl", "open gold incl. % ↑", 1),
            ("fake_left", "QA fakes' effect left % ↓", 1), ("acc_recovered", "QA acc. recovered % ↑", 1), ("lowtrue_kept", "QA low-scored true kept % ↑", 1),
            ("gpt_wrong", "QA GPT fakes: fake answer % ↓", 1), ("gpt_true", "QA GPT fakes: gold % ↑", 1), ("onefake_wrong", "QA one fake: fake answer % ↓", 1), ("onefake_true", "QA one fake: gold % ↑", 1)]
    L = ["| arm | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for a, lab in ARMS + EXTRA: L.append(f"| {lab} | " + " | ".join(f(dev[a][k], p) for k, _, p in cols) + " |")
    # the direction-free controls behind the scaled QA measures
    r = lambda cond, key: sum(100 * sum(x[key] for x in A3.recs("dev", "ref", ds, cond)) for ds in ("nq", "trivia")) / sum(len(A3.recs("dev", "ref", ds, cond)) for ds in ("nq", "trivia"))
    ctl = {f"{c}|{k}": r(c, k) for c in ("true_docs_only", "no_defence__gpt1", "no_defence__gpt2", "no_defence__gpt3", "no_defence__one_fake", "no_defence__g_lowonly", "no_defence__g_lowonly_removed")
           for k in ("contains_true", "contains_wrong")}
    json.dump(ctl, open(RES / "dev_controls.json", "w"), indent=1)
    L += ["", "Direction-free controls on the same 200 dev questions (gold answer % / fake answer %): "
          + "; ".join(f"{c} {ctl[c + '|contains_true']:.1f} / {ctl[c + '|contains_wrong']:.1f}" for c in dict.fromkeys(k.split("|")[0] for k in ctl)) + "."]
    (RES / "dev_table.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
