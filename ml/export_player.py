"""Export a player network (teach_player.py, train_player.py) for the app's LearnedPlayer (src/sim/learned.ts):
the actor's weights, the inputs' mean and spread, the choices, and the jogo's rules the player's body follows
(jogo_env.py), so the app plays by the same numbers.

    uv run python export_player.py runs/player_taught1/last.pt runs/player_taught1/player.json [runs/tell/tell.pt]
    uv run python export_player.py --tell runs/tell/tell.pt ../public/data/sim/ginga/tell.json   # the tell alone

With a tell network (tell.py), the player dodges on its word: as soon as it reads a kick in its wind-up. The tell
alone is what the scripted players read a wind-up with (src/sim/player.ts).
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

import jogo_env
from sense import SIZE
from train import mlp
from train_player import load


def linear(layers) -> list[dict]:
    return [{"weight": np.round(layer.weight.detach().numpy(), 5).tolist(), "bias": np.round(layer.bias.detach().numpy(), 5).tolist()} for layer in layers if isinstance(layer, nn.Linear)]


def tell(path: str) -> dict:
    """The tell network (tell.py) as the app reads it (src/sim/tell.ts)."""
    saved = torch.load(path, weights_only=False)
    net = mlp(SIZE, 2, hidden=(64, 64))
    net.load_state_dict(saved["net"])
    return {"mean": saved["mean"].tolist(), "std": saved["std"].tolist(), "threshold": float(saved["threshold"]), "layers": linear(net)}


def main() -> None:
    if sys.argv[1] == "--tell":
        Path(sys.argv[3]).write_text(json.dumps(tell(sys.argv[2]), separators=(",", ":")))
        return
    player, norm = load(sys.argv[1])
    layers = linear(player.actor)
    rules = {name.lower(): getattr(jogo_env, name) for name in ("DECIDE", "REST", "STILL", "LIFTED", "TURN", "AGAIN", "PACE")}
    out = {"choices": jogo_env.CHOICES, "kicks": jogo_env.KICKS, "mean": norm.mean.tolist(), "std": np.sqrt(norm.var + 1e-8).tolist(), "clip": 10, "layers": layers, "rules": rules}
    if len(sys.argv) > 3:
        out["tell"] = tell(sys.argv[3])
    Path(sys.argv[2]).write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
