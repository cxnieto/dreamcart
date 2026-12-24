"""Play the real game and the dream side by side with the same buttons, and measure where they part ways."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from .game import BALL_PADDLE, BRICK, PADDLE_Y, Breakout, player
from .model import CONTEXT, DreamNet


def load(path: str = "results/dreamnet.pt") -> DreamNet:
    ckpt = torch.load(path, map_location="cpu")
    model = DreamNet(ckpt["width"])
    model.load_state_dict(ckpt["state"])
    return model.eval()


def ball(frame: np.ndarray) -> tuple[float, float] | None:
    """Center of the ball: cells of the ball color above the paddle row."""
    ys, xs = np.nonzero(frame[:PADDLE_Y] == BALL_PADDLE)
    return (float(xs.mean()), float(ys.mean())) if len(xs) else None


def paddle(frame: np.ndarray) -> float | None:
    xs = np.nonzero(frame[PADDLE_Y] == BALL_PADDLE)[0]
    return float(xs.mean()) if len(xs) else None


@torch.no_grad()
def rollout(model: DreamNet, seed: int, steps: int) -> dict:
    rng = np.random.default_rng(seed + 100)
    game = Breakout(seed + 1000)
    frames, real = [], []
    for i in range(CONTEXT):
        frames.append(game.frame())
        if i < CONTEXT - 1:
            game.step(player(game, rng, 0.9))
    context = torch.from_numpy(np.stack(frames)).long()[None]
    out = {
        "ball_error": [],
        "paddle_error": [],
        "pixels_right": [],
        "bricks_real": [],
        "bricks_dream": [],
    }
    for _ in range(steps):
        action = player(game, rng, 0.9)
        reset = game.step(action)
        truth = game.frame()
        dream = model(context, torch.tensor([action])).argmax(1)[0].numpy().astype(np.uint8)
        context = torch.cat([context[:, 1:], torch.from_numpy(dream)[None, None].long()], 1)
        b_true, b_dream = ball(truth), ball(dream)
        out["ball_error"].append(
            float(np.hypot(b_true[0] - b_dream[0], b_true[1] - b_dream[1])) if b_true and b_dream else 99.0
        )
        p_true, p_dream = paddle(truth), paddle(dream)
        out["paddle_error"].append(abs(p_true - p_dream) if p_true is not None and p_dream is not None else 99.0)
        out["pixels_right"].append(float((truth == dream).mean()))
        out["bricks_real"].append(int((truth == BRICK).sum()))
        out["bricks_dream"].append(int((dream == BRICK).sum()))
        real.append(reset)
        if reset:
            break
    return out


def summarize(runs: list[dict], horizons=(10, 50, 100, 200)) -> dict:
    res = {"rollouts": len(runs)}
    for h in horizons:
        alive = [r for r in runs if len(r["ball_error"]) >= h]
        if not alive:
            continue
        res[f"step_{h}"] = {
            "rollouts": len(alive),
            "ball_within_2px": round(float(np.mean([r["ball_error"][h - 1] <= 2 for r in alive])), 3),
            "paddle_within_1px": round(float(np.mean([r["paddle_error"][h - 1] <= 1 for r in alive])), 3),
            "pixels_right": round(float(np.mean([r["pixels_right"][h - 1] for r in alive])), 4),
            "bricks_off_by": round(
                float(np.mean([abs(r["bricks_real"][h - 1] - r["bricks_dream"][h - 1]) / 3 for r in alive])),
                2,
            ),
        }
    first = [next((i for i, e in enumerate(r["ball_error"]) if e > 2), len(r["ball_error"])) for r in runs]
    res["steps_until_ball_drifts_median"] = int(np.median(first))
    return res


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    quick = "--quick" in sys.argv
    model = load(args[0] if args else "results/dreamnet.pt")
    runs = [rollout(model, s, 50 if quick else 200) for s in range(5 if quick else 60)]
    result = summarize(runs)
    print(json.dumps(result, indent=1))
    if not quick:
        Path("results/eval.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()


PALETTE = np.array([[10, 15, 30], [136, 146, 176], [139, 123, 255], [100, 255, 218]], dtype=np.uint8)


@torch.no_grad()
def strip(model: DreamNet, path: str, seed: int = 77, at=(1, 5, 10, 20, 40, 80)) -> None:
    """Real game on top, dream below, at a few steps after both start from the same four frames."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    game = Breakout(seed)
    frames = []
    for i in range(CONTEXT):
        frames.append(game.frame())
        if i < CONTEXT - 1:
            game.step(player(game, rng, 0.9))
    context = torch.from_numpy(np.stack(frames)).long()[None]
    cols = []
    for t in range(1, max(at) + 1):
        a = player(game, rng, 0.9)
        game.step(a)
        dream = model(context, torch.tensor([a])).argmax(1)[0].numpy().astype(np.uint8)
        context = torch.cat([context[:, 1:], torch.from_numpy(dream)[None, None].long()], 1)
        if t in at:
            col = np.vstack([PALETTE[game.frame()], np.full((2, 48, 3), 255, np.uint8), PALETTE[dream]])
            cols.append(np.pad(col, ((0, 0), (0, 2), (0, 0)), constant_values=255))
    img = Image.fromarray(np.hstack(cols))
    img.resize((img.width * 4, img.height * 4), Image.Resampling.NEAREST).save(path)
