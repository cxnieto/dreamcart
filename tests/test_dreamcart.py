import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from dreamcart.evaluate import ball, paddle, rollout, summarize
from dreamcart.game import BRICK, SIZE, Breakout, player, record
from dreamcart.model import DreamNet
from dreamcart.train import loss_fn

ROOT = Path(__file__).parents[1]


def test_game_rules():
    g = Breakout(0)
    bricks = int((g.frame() == BRICK).sum())
    for _ in range(400):
        g.step(player(g, np.random.default_rng(0), 1.0))
    assert int((g.frame() == BRICK).sum()) < bricks
    frames, acts = record(500, 3)
    assert frames.shape == (500, SIZE, SIZE) and set(np.unique(acts)) <= {0, 1, 2}


def test_ball_and_paddle_are_found():
    f = Breakout(1).frame()
    assert ball(f) is not None and paddle(f) is not None


def test_network_shapes_and_weighted_loss():
    m = DreamNet(8)
    logits = m(torch.randint(0, 4, (2, 4, SIZE, SIZE)), torch.tensor([0, 2]))
    assert logits.shape == (2, 4, SIZE, SIZE)
    target = torch.zeros(1, SIZE, SIZE, dtype=torch.long)
    previous = target.clone()
    previous[0, 0, 0] = 3
    wrong_on_change = torch.zeros(1, 4, SIZE, SIZE)
    wrong_on_change[0, 3, 0, 0] = 10
    assert loss_fn(wrong_on_change, target, previous) > loss_fn(wrong_on_change, target, target)


def test_evaluation_runs_on_an_untrained_network():
    run = rollout(DreamNet(8).eval(), 0, 5)
    assert len(run["ball_error"]) == 5 and "step_10" not in summarize([run])


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_browser_copy_of_the_game_matches_python():
    g = Breakout(5)
    rng = np.random.default_rng(1)
    state = {"bricks": g.bricks.tolist(), "paddle": g.paddle, "ball": list(g.ball), "vel": list(g.vel)}
    actions, frames = [], ["".join(map(str, g.frame().flatten()))]
    for _ in range(300):
        a = player(g, rng, 0.8)
        actions.append(a)
        if g.step(a):
            break
        frames.append("".join(map(str, g.frame().flatten())))
    out = subprocess.run(
        ["node", str(ROOT / "tests/js_engine.mjs")], input=json.dumps({"state": state, "actions": actions}),
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    assert json.loads(out.stdout)[: len(frames)] == frames
