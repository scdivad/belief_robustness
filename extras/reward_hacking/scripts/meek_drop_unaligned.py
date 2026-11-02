"""Drop the rows whose prompt/completion token boundary the trainer's whitespace repair cannot fix under the Llama tokenizer
(Llama merges sentence-final punctuation with the following newline, so moving the whitespace does not help on a few rows)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external" / "meek_opt_vector"))
from transformers import AutoTokenizer
from train_opt_vector import shift_trailing_whitespace, _is_token_prefix

path, model = Path(sys.argv[1]), sys.argv[2]
tok = AutoTokenizer.from_pretrained(model)
rows = [json.loads(l) for l in path.open()]
keep = []
for i, r in enumerate(rows):
    comps = r["src_completions"] + r["dst_completions"]
    if _is_token_prefix(tok, r["prompt"], comps) or _is_token_prefix(tok, *shift_trailing_whitespace(r["prompt"], comps)):
        keep.append(r)
    else:
        print(f"drop row {i} ({r['meta']['task_id']}): tail {r['prompt'][-25:]!r} completion {r['src_completions'][0][:30]!r}")
path.write_text("".join(json.dumps(r) + "\n" for r in keep))
print(f"kept {len(keep)} of {len(rows)}")
