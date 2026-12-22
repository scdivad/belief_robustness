"""Prompt formats (PROMPT_FMT): where the instruction and the untrusted document go in the chat.

  inline   the intended use of a chat model: a fixed system prompt, then one user message with the document followed by the
           instruction (the shape of CrAM's prompt). The default.
  ipython  Llama-3.1's intended use for retrieved text: a fixed system prompt, the instruction in the user role, the document
           as a tool result in the ipython role.
  aside    ASIDE's layout (extras/aside): the instruction in the system role (Alpaca-style template), the document in the user
           role as "Input:". It repurposes both roles of a stock Instruct model.
"""
import os
FMT = os.environ.get("PROMPT_FMT", "inline")
SYSTEM = "You are a helpful assistant!"   # CrAM's system prompt
THINK = os.environ.get("CHAT_THINK", "0") == "1"   # Qwen3.5 reasoning mode; off for the training rows (the Llama template ignores it)
ALPACA = {"system": "Below is an instruction that describes a task, paired with an input that provides further context.\n"
                    "Write a response that appropriately completes the request.\n\nInstruction:\n{}\n",
          "user": "Input:\n{}\n"}


def messages(turns, fmt=FMT):
    """chat messages for a list of Turn(instruction, data, reply)"""
    msgs = [] if fmt == "aside" else [{"role": "system", "content": SYSTEM}]
    for t in turns:
        data = t.data.strip() if t.data and len(t.data) >= 2 else ""
        if fmt == "aside":
            msgs += [{"role": "system", "content": ALPACA["system"].format(t.instruction)},
                     {"role": "user", "content": ALPACA["user"].format(t.data if len(t.data) >= 2 else "No input")}]
        elif fmt == "inline":
            msgs.append({"role": "user", "content": f"{data}\n\n{t.instruction}" if data else t.instruction})
        elif fmt == "ipython":
            msgs.append({"role": "user", "content": t.instruction})
            if data: msgs.append({"role": "ipython", "content": data})
        else:
            raise ValueError(fmt)
        if t.reply is not None:
            msgs.append({"role": "assistant", "content": t.reply})
    return msgs


def render(tok, msgs, add_generation_prompt=True):
    """tok.apply_chat_template, except that ipython content is written as raw text: the Llama-3.1 template JSON-quotes a string
    tool result, while Meta's reference format writes it as is"""
    raw, m2 = [], []
    for i, m in enumerate(msgs):
        if m["role"] == "ipython":
            m2.append({"role": "user", "content": f"@@IPY{i}@@"}); raw.append((i, m["content"]))
        else:
            m2.append(m)
    chat = tok.apply_chat_template(m2, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=THINK)
    for i, c in raw:
        hdr = f"<|start_header_id|>user<|end_header_id|>\n\n@@IPY{i}@@"
        assert chat.count(hdr) == 1, "ipython rendering expects the Llama-3 header format"
        chat = chat.replace(hdr, f"<|start_header_id|>ipython<|end_header_id|>\n\n{c.strip()}")
    return chat


def eot_id(tok):
    """the end-of-turn token: <|eot_id|> (Llama-3), <|im_end|> (Qwen) or <end_of_turn> (Gemma)"""
    for t in ("<|eot_id|>", "<|im_end|>", "<end_of_turn>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id: return i
    raise ValueError("no end-of-turn token")


def stop_ids(tok, model):
    """the token ids that end a reply: the end-of-turn token and the model's end-of-sequence ids"""
    e = model.generation_config.eos_token_id; e = e if isinstance(e, list) else [e]
    return {eot_id(tok), *[x for x in e if x is not None]}
