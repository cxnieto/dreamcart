"""Export the dream to ONNX and build one self-contained HTML page that plays it in the browser."""

import base64
import sys
from pathlib import Path

import torch

from .evaluate import load
from .model import CONTEXT

WEB = Path(__file__).resolve().parents[1] / "web"


def to_onnx(model, path: Path) -> Path:
    frames = torch.zeros(1, CONTEXT, 48, 48, dtype=torch.long)
    action = torch.zeros(1, dtype=torch.long)
    torch.onnx.export(
        model, (frames, action), str(path), input_names=["frames", "action"], output_names=["logits"],
        opset_version=17, dynamo=False,
    )  # fmt: skip
    return path


def page(onnx: Path, out: Path) -> Path:
    html = (WEB / "play.html").read_text(encoding="utf-8")
    html = html.replace("__MODEL__", base64.b64encode(onnx.read_bytes()).decode())
    out.write_text(html, encoding="utf-8")
    return out


def main() -> None:
    model = load(sys.argv[1] if len(sys.argv) > 1 else "results/dreamnet.pt")
    onnx = to_onnx(model, Path("results/dreamnet.onnx"))
    print(page(onnx, Path("docs/index.html")), f"{onnx.stat().st_size / 1e6:.1f} MB model")


if __name__ == "__main__":
    main()
