"""LoRA imitation and grouped on-policy updates through the shared runner."""

import argparse
import json
import random
import time
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from trl import GRPOConfig
from .model import CFG, load, render, Policy, logprobs
from .tasks import suite
from .environment import act, episode


def demonstration(t):
    samples = []

    def teacher(state):
        prior = state["history"]
        if t.stratum == "preference" and not prior:
            is_pop = "purchase population" in state["question"]
            raw = act(
                "ask_user",
                topic="population" if is_pop else "metric meaning",
                question="Which purchase population do you mean?"
                if is_pop
                else "How do you define a returning customer?",
            )
        elif t.glossary and not prior:
            raw = act("lookup_definition", term=next(iter(t.glossary)))
        elif t.stratum == "repair" and not prior:
            raw = act("execute_sql", sql=t.prompt.split("correct query: ")[1])
        else:
            raw = act("submit_sql", sql=t.reference)
        samples.append((state, raw))
        return raw

    assert episode(t, teacher)["success"]
    return samples


def advantages(rewards):
    values = torch.tensor(rewards, dtype=torch.float)
    return (values - values.mean()) / (values.std(unbiased=False) + 1e-8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["sft", "rl"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--adapter")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--visible-reward", action="store_true")
    p.add_argument("--steps", type=int, default=256)
    a = p.parse_args()
    if a.stage == "rl" and not (a.adapter or a.resume):
        p.error("RL starts from a supervised adapter")
    if a.out.exists() and not a.resume:
        p.error("choose a new output directory")
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    random.seed(42)
    latest = (a.out / "latest").read_text().strip() if a.resume else None
    model, tok = load(str(a.out / latest) if latest else a.adapter, True)
    if not (latest or a.adapter):
        model = get_peft_model(
            model,
            LoraConfig(
                r=CFG["lora_rank"],
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
    # Qwen and these LoRA layers have zero training dropout.
    # Recompute intermediate activations during backward on memory-limited hosts.
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    from .provenance import snapshot

    settings = dict(
        stage=a.stage, visible_reward=a.visible_reward, parent=a.adapter, config=CFG
    )
    settings_path = a.out / "settings.json"
    if latest and json.loads(settings_path.read_text()) != settings:
        p.error("checkpoint settings differ")
    settings_path.write_text(json.dumps(settings, indent=2))
    if not latest:
        (a.out / "provenance.json").write_text(
            json.dumps(snapshot(tok, a.adapter), indent=2)
        )
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=1e-4 if a.stage == "sft" else 1e-5,
    )
    tasks = [t for seed in CFG["train_seeds"] for t in suite("train", seed)]
    random.Random(42).shuffle(tasks)
    begin = 0
    if latest:
        snap = torch.load(a.out / latest / "state.pt", weights_only=True)
        opt.load_state_dict(snap["optimizer"])
        torch.set_rng_state(snap["rng"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(snap["cuda_rng"])
        begin = snap["cursor"]
        for logname in ("metrics.jsonl", "rollouts.jsonl"):
            log = a.out / logname
            if log.exists():
                previous = log.read_text().splitlines()
                kept = []
                for line in previous:
                    try:
                        if json.loads(line)["step"] < begin:
                            kept.append(line)
                    except json.JSONDecodeError:
                        break
                if len(kept) < len(previous):
                    log.rename(a.out / (logname + f".interrupted-{time.time_ns()}"))
                    log.write_text("".join(row + "\n" for row in kept))
    if a.stage == "rl":
        cfg = GRPOConfig(
            output_dir=str(a.out),
            num_generations=4,
            per_device_train_batch_size=4,
            bf16=False,
            fp16=False,
            use_cpu=model.device.type == "cpu",
            report_to=[],
        )
    for i in range(begin, a.steps):
        start = time.perf_counter()
        task = tasks[i % len(tasks)]
        tokens = 0
        opt.zero_grad()
        rewards = []
        mean_loss = 0.0
        if a.stage == "sft":
            spans = [
                (
                    render(tok, s),
                    tok.encode(raw, add_special_tokens=False) + [tok.eos_token_id],
                )
                for s, raw in demonstration(task)
            ]
            tokens = sum(len(action) for _, action in spans)
            for prefix, action in spans:
                loss = -logprobs(model, prefix, action).sum() / tokens
                mean_loss += loss.detach().item()
                loss.backward()
        else:
            model.eval()
            traces = []
            for _ in range(cfg.num_generations):
                policy = Policy(model, tok, sample=True)
                record = episode(task, policy, visible_only=a.visible_reward)
                rewards.append(int(record["success"]))
                traces.append(policy.trace)
                tokens += policy.tokens
            with (a.out / "rollouts.jsonl").open("a") as out:
                out.write(
                    json.dumps(
                        dict(step=i, task=task.key, rewards=rewards, traces=traces)
                    )
                    + "\n"
                )
            model.train()
            for trajectory, adv in zip(traces, advantages(rewards)):
                if not adv.item():
                    continue
                n = sum(len(action) for _, action, _ in trajectory)
                for prefix, action, old in trajectory:
                    new = logprobs(model, prefix, action)
                    ratio = (new - torch.tensor(old, device=new.device)).exp()
                    surrogate = torch.minimum(
                        ratio * adv.item(),
                        ratio.clamp(1 - cfg.epsilon, 1 + cfg.epsilon) * adv.item(),
                    )
                    (-surrogate.sum() / (n * len(traces))).backward()
        if any(p.grad is not None for p in model.parameters()):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        metrics = dict(
            step=i,
            stage=a.stage,
            task=task.key,
            rewards=rewards,
            action_nll=mean_loss if a.stage == "sft" else None,
            tokens=tokens,
            seconds=time.perf_counter() - start,
            device=str(model.device),
            peak_cuda_bytes=torch.cuda.max_memory_allocated()
            if torch.cuda.is_available()
            else 0,
        )
        with (a.out / "metrics.jsonl").open("a") as out:
            out.write(json.dumps(metrics) + "\n")
        if (i + 1) % 16 == 0 or i + 1 == a.steps:
            dest = a.out / f"step-{i + 1}"
            model.save_pretrained(dest)
            tok.save_pretrained(dest)
            torch.save(
                dict(
                    cursor=i + 1,
                    optimizer=opt.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available()
                    else [],
                ),
                dest / "state.pt",
            )
            pointer = a.out / "latest.tmp"
            pointer.write_text(dest.name)
            pointer.replace(a.out / "latest")


if __name__ == "__main__":
    main()
