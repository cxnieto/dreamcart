# dreamcart

A game with no game code. A neural network watched 200,000 frames of Breakout being played and learned to draw the next frame from the last four and the button you press. Play it in the browser next to the real game, with the same buttons, and see where its dream comes apart.

![Real game on top, the dream below, 1, 5, 10, 20, 40 and 80 steps after both start from the same frames](docs/strip.png)

```
pip install -e ".[dev]"
python -m dreamcart.export      # builds docs/index.html with the model inside
```

Play it at **https://cxnieto.github.io/dreamcart/**, or open `docs/index.html` in a browser. The network runs there through onnxruntime-web: arrows or A/D to move, and **Volver a sincronizar** copies the real game into the dream again.

## How it works

- `game.py`: the real game, a 48×48 Breakout with four colors, and a scripted player that follows the ball with some random moves so the data has mistakes in it.
- `model.py`: a small U-Net (340k parameters). In: the last 4 frames as color planes and the button. Out: the color of each of the 2,304 cells of the next frame.
- `train.py`:
  1. **Copy the real game** for 10,000 steps: always shown real frames. Cells that change between frames weigh 20 times more, because almost every cell is background and the ball is 4 cells.
  2. **Live with its own mistakes** for 4,000 steps: it plays up to 8 frames ahead on its own drawings and is graded on each, with stray pixels and fake ball marks added to its input.
- `evaluate.py`: plays the real game and the dream with the same buttons from the same four frames and measures where they part.
- The browser page has its own copy of the real game. A test steps it next to the Python one and checks that 300 frames come out identical.

## Results

60 games of 200 steps (`results/eval.json`). "Ball right" means within 2 cells of the real ball.

| Steps after the start | 10 | 50 | 100 | 200 |
|---|---:|---:|---:|---:|
| Ball right | 100% | 21% | 0% | 0% |
| Paddle within 1 cell | 20% | 4% | 2% | 4% |
| Cells right | 99.2% | 96.4% | 90.6% | 85.7% |
| Bricks off by | 0 | 3 | 19 | 28 |

The ball follows the real one for 17 steps (median). Only the first training stage, without living with its own mistakes, it held for 2: by step 25 the ball had grown into noise that covered half the screen. The second stage is what makes it playable.

What still fails:

- **The paddle.** Predicted one step from real frames it is right 97% of the time, but on its own drawings it breaks into pieces within a few steps. The model knows where the paddle goes; small errors in its own input are what it cannot undo.
- **Long games.** After about 50 steps the dream loses the ball and starts drawing bricks that were never there. Training it on longer stretches of its own output helped (17 steps instead of 2) and is the obvious next step, along with a bigger model.
- A variant trained without the added noise did worse: the ball held 11 steps instead of 17.

The same idea, at a much larger scale, is behind research that runs games like DOOM inside a diffusion model. This is the version that fits on a laptop CPU in about 90 minutes of training.

## Limits

- One small game, one scripted player. It has not seen strategies the player never used.
- When the ball is lost the real game restarts at a random spot. The dream cannot know where, so those moments are left out of the numbers.

## Development

```
ruff check . && ruff format --check . && pytest -q
python -m dreamcart.train && python -m dreamcart.evaluate
```

## License

MIT
