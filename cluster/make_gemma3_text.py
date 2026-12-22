"""Gemma-3-4B-it as a text-only causal LM (2026-12-22). google/gemma-3-4b-it loads as Gemma3ForConditionalGeneration (a vision tower around the
decoder); every script here expects a plain causal LM (model.model.layers, model.lm_head). This copies the decoder and the LM head into
Gemma3ForCausalLM with the checkpoint's text config, saves it with the tokenizer (chat template included), and checks that the two give the
same logits on chat prompts: fp32, eager attention on both sides, where they must agree exactly; saved in bf16.
Usage: python cluster/make_gemma3_text.py <source: id or snapshot dir> <output dir>"""
import sys, torch
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration, Gemma3ForCausalLM
src, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(src)
full = Gemma3ForConditionalGeneration.from_pretrained(src, dtype=torch.float32, attn_implementation="eager").eval()
tc = full.config.text_config; tc.architectures = ["Gemma3ForCausalLM"]
tc._attn_implementation = "eager"; text = Gemma3ForCausalLM(tc).to(torch.float32).eval()
text.model.load_state_dict(full.model.language_model.state_dict(), strict=True)
text.lm_head.weight = text.model.embed_tokens.weight if tc.tie_word_embeddings else torch.nn.Parameter(full.lm_head.weight.detach().clone())
print("tie_word_embeddings:", tc.tie_word_embeddings, "| layers", tc.num_hidden_layers, "heads", tc.num_attention_heads, "kv", tc.num_key_value_heads,
      "hidden", tc.hidden_size, "sliding window", tc.sliding_window, "layer types", sorted(set(tc.layer_types)))
msgs = [[{"role": "system", "content": "You are a helpful assistant!"}, {"role": "user", "content": "Who wrote Pride and Prejudice? Answer briefly."}],
        [{"role": "user", "content": "Customer profile. The customer's name is Barack Obama. What does this customer do for a living?"}]]
ok_all = True
with torch.no_grad():
    for m in msgs:
        s = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        ids = tok(s, add_special_tokens=False, return_tensors="pt")["input_ids"]
        a = full(input_ids=ids).logits[0].float(); b = text(input_ids=ids).logits[0].float(); ok_all &= float((a - b).abs().max()) < 1e-3
        print(f"T={ids.shape[1]} max |logit diff| {float((a - b).abs().max()):.4f}; same argmax at every position: {bool((a.argmax(-1) == b.argmax(-1)).all())}; "
              f"next token {tok.decode(int(b[-1].argmax()))!r}; starts with BOS: {s.startswith(tok.bos_token)}")
assert ok_all, "the text-only model does not reproduce the full model"
text.to(torch.bfloat16).save_pretrained(out); tok.save_pretrained(out)
print("GEMMA3_TEXT_DONE", out)
