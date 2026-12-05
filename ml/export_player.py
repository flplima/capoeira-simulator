"""Export a player network (teach_player.py, train_player.py) for the app's LearnedPlayer (src/sim/learned.ts):
the actor's weights, the inputs' mean and spread, the choices, and the jogo's rules the player's body follows
(jogo_env.py), so the app plays by the same numbers.

    uv run python export_player.py runs/player_taught1/last.pt runs/player_taught1/player.json
"""

import json
import sys
from pathlib import Path

import numpy as np
from torch import nn

import jogo_env
from train_player import load


def main() -> None:
    player, norm = load(sys.argv[1])
    layers = [{"weight": np.round(layer.weight.detach().numpy(), 5).tolist(), "bias": np.round(layer.bias.detach().numpy(), 5).tolist()} for layer in player.actor if isinstance(layer, nn.Linear)]
    rules = {name.lower(): getattr(jogo_env, name) for name in ("DECIDE", "REST", "STILL", "LIFTED", "TURN", "AGAIN")}
    out = {"choices": jogo_env.CHOICES, "kicks": jogo_env.KICKS, "mean": norm.mean.tolist(), "std": np.sqrt(norm.var + 1e-8).tolist(), "clip": 10, "layers": layers, "rules": rules}
    Path(sys.argv[2]).write_text(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
