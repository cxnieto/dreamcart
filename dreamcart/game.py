"""The real game: a tiny Breakout on a 48x48 grid of four colors. The network has to learn this."""

from dataclasses import dataclass, field

import numpy as np

SIZE = 48
BG, WALL, BRICK, BALL_PADDLE = 0, 1, 2, 3
COLORS = 4
LEFT, STAY, RIGHT = 0, 1, 2
PADDLE_W, PADDLE_Y = 8, 44
BRICK_ROWS = (6, 8, 10, 12)


@dataclass
class Breakout:
    seed: int = 0
    rng: np.random.Generator = field(init=False)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.reset()

    def reset(self):
        self.bricks = np.ones((len(BRICK_ROWS), 11), dtype=bool)
        self.paddle = int(self.rng.integers(2, SIZE - 2 - PADDLE_W))
        self.ball = [int(self.rng.integers(10, 38)), 24]
        self.vel = [int(self.rng.choice([-1, 1])), 1]

    def frame(self) -> np.ndarray:
        f = np.zeros((SIZE, SIZE), dtype=np.uint8)
        f[0:2, :] = WALL
        f[:, 0:2] = WALL
        f[:, SIZE - 2 :] = WALL
        for r, y in enumerate(BRICK_ROWS):
            for c in range(11):
                if self.bricks[r, c]:
                    f[y : y + 1, 3 + c * 4 : 3 + c * 4 + 3] = BRICK
        f[PADDLE_Y : PADDLE_Y + 2, self.paddle : self.paddle + PADDLE_W] = BALL_PADDLE
        x, y = self.ball
        f[y : y + 2, x : x + 2] = BALL_PADDLE
        return f

    def _brick_at(self, x: int, y: int):
        for r, by in enumerate(BRICK_ROWS):
            if by == y:
                c, off = divmod(x - 3, 4)
                if 0 <= c < 11 and off < 3 and self.bricks[r, c]:
                    return r, c
        return None

    def step(self, action: int) -> bool:
        """Advance one tick. Returns True when the ball was lost and the board restarted."""
        self.paddle = int(np.clip(self.paddle + (action - 1) * 2, 2, SIZE - 2 - PADDLE_W))
        x, y = self.ball
        vx, vy = self.vel
        nx, ny = x + vx, y + vy
        if nx < 2 or nx + 2 > SIZE - 2:
            vx, nx = -vx, x - vx
        if ny < 2:
            vy, ny = -vy, y - vy
        hit = next(
            (b for b in (self._brick_at(px, py) for px in (nx, nx + 1) for py in (ny, ny + 1)) if b),
            None,
        )
        if hit:
            self.bricks[hit] = False
            vy, ny = -vy, y
        if vy > 0 and ny + 2 > PADDLE_Y and y + 2 <= PADDLE_Y and self.paddle - 1 <= nx <= self.paddle + PADDLE_W - 1:
            vy, ny = -1, PADDLE_Y - 2
            offset = nx + 1 - (self.paddle + PADDLE_W // 2)
            vx = -1 if offset < 0 else 1
        self.ball, self.vel = [nx, ny], [vx, vy]
        if ny > SIZE - 2 or not self.bricks.any():
            self.reset()
            return True
        return False


def player(game: Breakout, rng: np.random.Generator, skill: float) -> int:
    """A scripted player that follows the ball, with some random moves so the data covers mistakes."""
    if rng.random() > skill:
        return int(rng.integers(0, 3))
    target = game.ball[0] + 1 - PADDLE_W // 2
    return RIGHT if game.paddle < target - 1 else LEFT if game.paddle > target + 1 else STAY


def record(frames: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Frames (N, 48, 48) and the action taken after each frame (N,)."""
    rng = np.random.default_rng(seed + 1)
    game = Breakout(seed)
    out = np.empty((frames, SIZE, SIZE), dtype=np.uint8)
    acts = np.empty(frames, dtype=np.uint8)
    skill = 0.8
    for i in range(frames):
        if i % 500 == 0:
            skill = float(rng.uniform(0.4, 0.95))
        out[i] = game.frame()
        acts[i] = player(game, rng, skill)
        game.step(int(acts[i]))
    return out, acts
