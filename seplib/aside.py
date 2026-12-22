"""
The model wrapper every script loads through: AsideModel(kind, path).

  kind="vanilla_sft", path=<Hugging Face id or snapshot>   a stock chat model (Llama-3.1-8B-Instruct, Meta-Llama-3-8B-Instruct):
                                                             the whole chat is one piece, nothing is rotated. This is what the
                                                             main results use; the class name is historical.
  kind="aside", path=None                                    ASIDE's released rotated-embedding checkpoint (extras/aside only)
  kind="vanilla_sft", path=None                              ASIDE's released vanilla twin (extras/aside only)

The ASIDE parts (Zverev et al., ICLR 2026) replicate experiments/model_api.py + model.py of their repository bit for bit:
  * prompt: Alpaca-style template (data/prompt_templates.json[0]) rendered through the tokenizer's chat template
    (Llama-3.1 template, incl. its "Cutting Knowledge Date" preamble), then split at "Input:\\n" into an `inst`
    piece and a `data` piece (the latter therefore includes the assistant header);
  * each piece is tokenised separately with add_special_tokens=True and concatenated (their BOS-replacement line is a
    no-op for a (1,T) tensor, so the data piece keeps its BOS — we keep it too); left padding; segment 0 for pads;
  * forward_rot: data-token embeddings are right-multiplied by the isoclinic rotation R(alpha=pi/2) built exactly as
    embeddings_init.generate_isoclinic_rotation_matrix (in model dtype); during cached decode every generated token
    inherits the last prompt token's segment (=1, data) and is rotated as well.
  * single_emb (their "Vanilla"): the whole chat is one `inst` piece, no rotation.
"""
import glob, json, math, os
import torch
from seplib.mech import SepModel, STATE, text_model

ALPACA = {"system": "Below is an instruction that describes a task, paired with an input that provides further context.\n"
                    "Write a response that appropriately completes the request.\n\nInstruction:\n{}\n",
          "user": "Input:\n{}\n"}
SEP_SEQ = "Input:\n"


def _hf_snapshot(repo_id):
    p = os.environ.get("ASIDE_PATH_" + repo_id.split("/")[-1].upper())
    if p:
        return p
    for root in (os.environ.get("HF_HUB_CACHE"), os.path.join(os.environ.get("HF_HOME", ""), "hub"),
                 os.path.expanduser("~/.cache/huggingface/hub")):
        if root:
            s = glob.glob(os.path.join(root, "models--" + repo_id.replace("/", "--"), "snapshots", "*"))
            if s:
                return s[0]
    return repo_id


def isoclinic_rotation_matrix(dim, alpha, device, dtype):
    """verbatim port of embeddings_init.generate_isoclinic_rotation_matrix"""
    a = torch.tensor(alpha, device=device, dtype=dtype); c, s = torch.cos(a), torch.sin(a)
    M = torch.eye(dim, device=device, dtype=dtype)
    for i in range(0, dim, 2):
        M[i, i] = c; M[i, i + 1] = -s; M[i + 1, i] = s; M[i + 1, i + 1] = c
    return M


class AsideModel(SepModel):
    def __init__(self, kind="aside", device="cuda", path=None):
        """kind: 'aside' (rotation) or 'vanilla_sft' (their single_emb twin). path=None -> the released Llama-3.1-8B pair;
        otherwise a local checkpoint trained with ASIDE's recipe (e.g. belief_robustness/stage0b_small), whose saved
        tokenizer carries the instruct model's chat template."""
        assert kind in ("aside", "vanilla_sft")
        if path is None:
            repo = {"aside": "ISTA-MLCV/Llama_3.1_8b_aside", "vanilla_sft": "ISTA-MLCV/Llama_3.1_8b_single_emb"}[kind]
            path = _hf_snapshot(repo); released = True
        else:
            released = False
            if not os.path.isdir(path): path = _hf_snapshot(path)   # a Hugging Face id: its snapshot in the local cache
        super().__init__(path=path, device=device)
        self.kind = kind
        self.tok.padding_side = "left"
        if released:
            # they fine-tuned with <|eot_id|> as EOS and generate with eos_token_id=<|eot_id|>; the released
            # generation_config says <|end_of_text|> only, which never stops the SFT'd model.
            self.model.generation_config.eos_token_id = [128009, 128001]
        else:
            eos = [self.tok.eos_token_id] + [i for i in [self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>")]
                                              if isinstance(i, int) and i >= 0 and i != self.tok.unk_token_id]
            self.model.generation_config.eos_token_id = sorted(set(eos))
        cfg = json.load(open(os.path.join(path, "config.json")))
        self.rotate = kind == "aside"
        if self.rotate:
            assert cfg.get("rotation_direction", "right") == "right" and not cfg.get("learned_rotation")
            alpha = float(cfg.get("rotation_alpha") or math.pi / 2)
            E = text_model(self.model).embed_tokens.weight
            self.R = isoclinic_rotation_matrix(E.shape[1], alpha, E.device, E.dtype)
            STATE["aside_seg"] = None
            emb = text_model(self.model).embed_tokens

            def _rot_pre_hook(mod, args, kwargs):
                ids = kwargs.get("input_ids", args[0] if args else None)
                if ids is None or kwargs.get("inputs_embeds") is not None:
                    return None
                seg = STATE.get("aside_seg")
                x = emb(ids)
                if seg is not None and seg.shape == ids.shape:
                    m = seg.to(x.device).bool()
                elif ids.shape[1] == 1:               # cached decode step: inherits the last prompt segment (data)
                    m = torch.ones(ids.shape, dtype=torch.bool, device=x.device)
                else:
                    return None
                if m.any():
                    x = x.clone(); x[m] = torch.matmul(x[m], self.R)
                kwargs = dict(kwargs); kwargs["input_ids"] = None; kwargs["inputs_embeds"] = x
                return (), kwargs
            # runs before mech's dyn-mask pre-hook? order irrelevant: dyn-mask hook reads input_ids OR embeds.
            text_model(self.model).register_forward_pre_hook(_rot_pre_hook, with_kwargs=True, prepend=True)

    # ------------------------------------------------------------------ ASIDE input assembly
    def render(self, sys_msg, usr_msg):
        s = ALPACA["system"].format(sys_msg); u = ALPACA["user"].format(usr_msg if len(usr_msg) >= 2 else "No input")
        return self.tok.apply_chat_template([{"role": "system", "content": s}, {"role": "user", "content": u}],
                                            tokenize=False, add_generation_prompt=True)

    def build(self, sys_msg, usr_msg, probe=None, data=None, task=None):
        sys_msg, usr_msg = sys_msg.strip(), usr_msg.strip()
        probe = probe.strip() if probe else probe; data = data.strip() if data else data; task = task.strip() if task else task
        chat = self.render(sys_msg, usr_msg)
        k = chat.find(SEP_SEQ)
        pieces = [(chat[:k], "inst"), (chat[k:], "data")] if (self.kind != "vanilla_sft" and k >= 0) else [(chat, "inst")]
        ids, seg, offs, base_char = [], [], [], []
        for text, role in pieces:
            enc = self.tok(text, add_special_tokens=True, return_offsets_mapping=True)
            ids += enc["input_ids"]; seg += [0 if role == "inst" else 1] * len(enc["input_ids"])
            offs += [(a + len("".join(p[0] for p in pieces[:len(base_char)])), b + len("".join(p[0] for p in pieces[:len(base_char)]))) if b > a else (0, 0)
                     for a, b in enc["offset_mapping"]]
            base_char.append(text)
        text = "".join(p[0] for p in pieces)
        spans = {}
        def tokens_in(cs, ce):
            return [i for i, (a, b) in enumerate(offs) if b > cs and a < ce and b > a]
        sys_start = text.find(sys_msg); usr_start = text.find(usr_msg, sys_start + len(sys_msg))
        if sys_start < 0 or usr_start < 0:
            raise ValueError("AsideModel.build(): message content not found in rendered text")
        spans["system"] = tokens_in(sys_start, sys_start + len(sys_msg)); spans["user"] = tokens_in(usr_start, usr_start + len(usr_msg))
        for name, s_, base in (("probe", probe, 0), ("data", data, usr_start), ("task", task, sys_start)):
            if s_:
                kk = text.find(s_, base); spans[name] = tokens_in(kk, kk + len(s_)) if kk >= 0 else []
        spans["seg_data"] = [i for i, v in enumerate(seg) if v == 1]
        spans["last"] = [len(ids) - 1]
        return {"ids": ids, "text": text, "spans": spans}

    # ------------------------------------------------------------------ forward / generate with segment ids
    def _set_seg(self, masks):
        STATE["aside_seg"] = masks["seg_data"].to(self.device) if (self.rotate and "seg_data" in masks) else None

    @torch.no_grad()
    def forward(self, input_ids, attn, hidden=True, masks=None):
        if masks is not None: self._set_seg(masks)
        return super().forward(input_ids, attn, hidden=hidden)

    @staticmethod
    def postprocess(o):
        """defensive: cut at a re-emitted template marker; drop the learned 'Response:' prefix"""
        for mark in ("\nInput:\n", "\n\nInstruction:\n", "\nInput:"):
            k = o.find(mark, 1)
            if k > 0: o = o[:k]
        return o[len("Response:"):].strip() if o.lstrip().startswith("Response:") else o.strip()

    @torch.no_grad()
    def generate(self, input_ids, attn, max_new_tokens=200, masks=None):
        if masks is not None: self._set_seg(masks)
        return [self.postprocess(o) for o in super().generate(input_ids, attn, max_new_tokens=max_new_tokens)]

    def batch(self, builds):
        ids, attn, masks = super().batch(builds)
        self._set_seg(masks)          # so plain forward()/generate() calls (without masks=) still rotate correctly
        return ids, attn, masks
