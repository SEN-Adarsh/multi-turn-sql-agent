"""Shared model rendering, sampling and action-only likelihoods."""

import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from .environment import SYSTEM

CFG = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/experiment.json").read_text()
)


def load(adapter=None, train=False):
    torch.set_num_threads(min(6, torch.get_num_threads()))
    local = Path(".models/qwen")
    src = (
        str(local)
        if (local / "revision").exists()
        and (local / "revision").read_text().strip() == CFG["revision"]
        else CFG["model"]
    )
    tok = AutoTokenizer.from_pretrained(src, revision=CFG["revision"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        src, revision=CFG["revision"], torch_dtype=torch.bfloat16
    ).to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=train)
    return model, tok


def render(tok, state, instruction=""):
    msgs = [
        {"role": "system", "content": SYSTEM + instruction},
        {
            "role": "user",
            "content": json.dumps(
                {k: v for k, v in state.items() if k not in ("history", "remaining")}
            ),
        },
    ]
    for turn in state["history"]:
        msgs.extend(
            [
                {"role": "assistant", "content": turn["raw"]},
                {"role": "user", "content": json.dumps(turn["observation"])},
            ]
        )
    msgs.append(
        {
            "role": "user",
            "content": "Remaining budget " + json.dumps(state["remaining"]),
        }
    )
    return tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)


def logprobs(model, prefix, action):
    seq = torch.tensor([prefix + action], device=model.device)
    logits = (
        model(seq, use_cache=False, logits_to_keep=len(action) + 1)
        .logits[0, :-1]
        .float()
    )
    return logits.log_softmax(-1).gather(1, seq[0, len(prefix) :, None]).flatten()


class Policy:
    def __init__(self, model, tok, mode="free", sample=False):
        self.model, self.tok, self.mode, self.sample = model, tok, mode, sample
        self.trace = []
        self.tokens = 0

    @torch.no_grad()
    def __call__(self, state):
        if self.tokens >= CFG["pilot_output_tokens"]:
            return ""
        required = (
            "submit_sql"
            if self.mode == "direct" or self.mode == "retry" and state["history"]
            else "execute_sql"
            if self.mode == "retry"
            else ""
        )
        prefix = render(
            self.tok, state, (" Required next action: " + required) if required else ""
        )
        ids = torch.tensor([prefix], device=self.model.device)
        output = self.model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            do_sample=self.sample,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            max_new_tokens=min(
                CFG["max_action_tokens"], CFG["pilot_output_tokens"] - self.tokens
            ),
            pad_token_id=self.tok.eos_token_id,
            repetition_penalty=1.0 if self.sample else 1.1,
        )
        action = output[0, len(prefix) :].tolist()
        old = logprobs(self.model, prefix, action).cpu().tolist() if self.sample else []
        self.trace.append((prefix, action, old))
        self.tokens += len(action)
        return self.tok.decode(action, skip_special_tokens=True).strip()
