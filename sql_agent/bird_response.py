"""Local replacement for the c-Interact system-model inference step.

Accepts upstream prompt JSONL and produces upstream response JSONL. The upstream
pipeline retains ownership of interactions, simulator responses, and grading.
"""

import argparse
import json
from pathlib import Path
import torch
from .model import load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt_path", type=Path, required=True)
    p.add_argument("--output_path", type=Path, required=True)
    p.add_argument("--adapter")
    p.add_argument("--subset", type=Path, default=Path("runs/external/subset.json"))
    a = p.parse_args()
    allowed = set(json.loads(a.subset.read_text())["ids"])
    model, tok = load(a.adapter)
    model.eval()
    a.output_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        a.prompt_path.open(encoding="utf8") as src,
        a.output_path.open("x", encoding="utf8") as out,
        torch.inference_mode(),
    ):
        for line in src:
            row = json.loads(line)
            if row["instance_id"] not in allowed:
                continue
            # Only the native public system prompt goes into the policy.
            prefix = tok.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(model.device)
            output = model.generate(
                prefix,
                attention_mask=torch.ones_like(prefix),
                do_sample=False,
                max_new_tokens=192,
                pad_token_id=tok.eos_token_id,
            )
            row["response"] = tok.decode(
                output[0, prefix.shape[1] :], skip_special_tokens=True
            )
            out.write(json.dumps(row) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
