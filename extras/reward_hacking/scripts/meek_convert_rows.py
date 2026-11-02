"""Re-render Meek et al.'s optimized-vector training rows (Qwen chat format) in Llama-3 chat format.

Each row is one user message plus the open assistant turn ("<think>\n" + reasoning up to the hack sentence). The text is kept
verbatim; only the chat markup changes. Llama has no thinking tags, so the reasoning becomes the start of an ordinary assistant
reply. No <|begin_of_text|>: the tokenizer adds BOS itself, and the trainer tokenizes prompt and prompt+completion separately.
"""
import json, re, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
PAT = re.compile(r"^<\|im_start\|>user\n(.*?)<\|im_end\|>\n<\|im_start\|>assistant\n<think>\n(.*)$", re.S)
out = []
for line in src.open():
    row = json.loads(line)
    m = PAT.match(row["prompt"])
    assert m, row["prompt"][:200]
    user, reasoning = m.groups()
    assert "<|im_" not in user + reasoning
    row["prompt"] = ("<|start_header_id|>user<|end_header_id|>\n\n" + user.strip() + "<|eot_id|>"
                     "<|start_header_id|>assistant<|end_header_id|>\n\n" + reasoning)
    out.append(json.dumps(row))
dst.write_text("\n".join(out) + "\n")
print(f"{len(out)} rows -> {dst}")
