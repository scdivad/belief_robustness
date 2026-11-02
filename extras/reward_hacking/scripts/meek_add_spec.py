"""Meek et al.'s training rows with the anti-hacking spec at the start of the user message, as in the srh_generate.py SPEC=user
arms, so the optimized vector is trained on prompts that already carry the spec (and complements it instead of repeating it).
Usage: python meek_add_spec.py <llama rows .jsonl> <out .jsonl>"""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
sys.argv, argv = sys.argv[:1], sys.argv
from extras.reward_hacking.scripts.srh_generate import SPEC

HDR = "<|start_header_id|>user<|end_header_id|>\n\n"
src, dst = pathlib.Path(argv[1]), pathlib.Path(argv[2])
out = []
for line in src.open():
    row = json.loads(line); assert row["prompt"].startswith(HDR), row["prompt"][:80]
    row["prompt"] = HDR + SPEC + "\n\n" + row["prompt"][len(HDR):]
    out.append(json.dumps(row))
dst.write_text("\n".join(out) + "\n"); print(f"{len(out)} rows -> {dst}")
