"""Export a player network (teach_player.py, train_player.py) for the app's LearnedPlayer (src/sim/learned.ts):
the actor's weights, the inputs' mean and spread, the choices, and the jogo's rules the player's body follows
(jogo_env.py), so the app plays by the same numbers.

    uv run python export_player.py runs/player_taught1/last.pt runs/player_taught1/player.json [runs/tell/tell.pt]

With a tell network (tell.py), the player dodges on its word: as soon as it reads a kick in its wind-up.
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


def main() -> None:
    player, norm = load(sys.argv[1])
    layers = linear(player.actor)
    rules = {name.lower(): getattr(jogo_env, name) for name in ("DECIDE", "REST", "STILL", "LIFTED", "TURN", "AGAIN", "PACE")}
    out = {"choices": jogo_env.CHOICES, "kicks": jogo_env.KICKS, "mean": norm.mean.tolist(), "std": np.sqrt(norm.var + 1e-8).tolist(), "clip": 10, "layers": layers, "rules": rules}
    if len(sys.argv) > 3:
        saved = torch.load(sys.argv[3], weights_only=False)
        net = mlp(SIZE, 2, hidden=(64, 64))
        net.load_state_dict(saved["net"])
        out["tell"] = {"mean": saved["mean"].tolist(), "std": saved["std"].tolist(), "threshold": float(saved["threshold"]), "layers": linear(net)}
    Path(sys.argv[2]).write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
