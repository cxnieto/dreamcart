"""Train DreamNet on recorded play. Phase 1 learns from real frames; phase 2 learns to recover from its own mistakes."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .game import record
from .model import CONTEXT, DreamNet

CHANGED_WEIGHT = 20.0


def loss_fn(logits: torch.Tensor, target: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    """Pixels that change between frames are rare but they are the game, so they weigh more."""
    per_pixel = F.cross_entropy(logits, target, reduction="none")
    weight = 1 + CHANGED_WEIGHT * (target != previous).float()
    return (per_pixel * weight).sum() / weight.sum()


def corrupt(context: torch.Tensor, rate: float, gen: torch.Generator) -> torch.Tensor:
    """Small mistakes like the ones the network makes on its own: stray pixels and a smeared ball."""
    if rate <= 0:
        return context
    noisy = context.clone()
    flip = torch.rand(noisy.shape, generator=gen) < rate
    noisy[flip] = torch.randint(0, 4, (int(flip.sum()),), generator=gen)
    b, _, h, w = noisy.shape
    for i in range(b):
        if torch.rand(1, generator=gen) < 0.5:
            y, x = (
                int(torch.randint(4, h - 6, (1,), generator=gen)),
                int(torch.randint(2, w - 4, (1,), generator=gen)),
            )
            noisy[i, -1, y : y + 2, x : x + 2] = 3
    return noisy


def batch(
    frames: torch.Tensor,
    acts: torch.Tensor,
    size: int,
    horizon: int,
    rng: np.random.Generator,
):
    idx = torch.from_numpy(rng.integers(CONTEXT, len(frames) - horizon, size))
    offsets = torch.arange(-CONTEXT, horizon)
    clips = frames[idx[:, None] + offsets]
    actions = acts[idx[:, None] + torch.arange(-1, horizon - 1)]
    return clips, actions


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=200_000)
    p.add_argument("--steps", type=int, default=10_000)
    p.add_argument("--rollout-steps", type=int, default=3_000)
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--out", default="results/dreamnet.pt")
    p.add_argument("--resume", help="start from this checkpoint")
    p.add_argument("--noise", type=float, default=0.0, help="share of context pixels to corrupt")
    p.add_argument("--lr", type=float, default=2e-3)
    a = p.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    f, ac = record(a.frames, seed=1)
    frames, acts = torch.from_numpy(f).long(), torch.from_numpy(ac).long()
    model = DreamNet(a.width)
    if a.resume:
        model.load_state_dict(torch.load(a.resume)["state"])
    opt = torch.optim.AdamW(model.parameters(), a.lr)
    total = a.steps + a.rollout_steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.05)
    gen = torch.Generator().manual_seed(1)
    log, start = [], time.time()
    for step in range(total):
        rolled = step - a.steps
        horizon = 1 if rolled < 0 else min(a.horizon, 2 + rolled * (a.horizon - 1) // max(a.rollout_steps // 2, 1))
        clips, actions = batch(frames, acts, a.batch, horizon, rng)
        context = corrupt(clips[:, :CONTEXT], a.noise, gen) if rolled >= 0 else clips[:, :CONTEXT]
        loss = torch.zeros(())
        for k in range(horizon):
            logits = model(context, actions[:, k])
            target = clips[:, CONTEXT + k]
            loss = loss + loss_fn(logits, target, context[:, -1]) / horizon
            context = torch.cat([context[:, 1:], logits.argmax(1, keepdim=True).detach()], 1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 200 == 0 or step == total - 1:
            log.append(
                {
                    "step": step,
                    "loss": round(loss.item(), 5),
                    "minutes": round((time.time() - start) / 60, 1),
                }
            )
            print(json.dumps(log[-1]), flush=True)
            Path(a.out).parent.mkdir(exist_ok=True)
            torch.save({"width": a.width, "state": model.state_dict()}, a.out)
    Path(a.out).with_suffix(".log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
