"""Record the body's state at the moment a kick or an esquiva network hands it back to the ginga network, for the
ginga to practise taking over from (train.py --skill ginga --handbacks).

    uv run python handbacks.py runs/ginga/last.pt --kicks runs/kicks/last.pt --esquiva runs/esquiva/last.pt   # → data/handbacks.npz

A ginga trained only on its own cycle gets better at that and worse at the state a kick leaves it in: one that
walked better stood 660 of 720 moves where the one before stood 697. Here the shipped networks play at random
tempos with moves asked for now and then, and each time the move's network lets go (brain.MOVE_HANDBACK after the
move) the whole state is saved.
"""

import argparse

import numpy as np

from brain import MOVE_HANDBACK, Brain
from env import GingaEnv
from env_consts import references


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--kicks", required=True)
    parser.add_argument("--esquiva")
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--size", type=int, default=3, help="kick size level asked for")
    parser.add_argument("--out", default="data/handbacks.npz")
    parser.add_argument("--variant", default="", help="a set of references under trial (env_consts.references; default: the shipped ones)")
    args = parser.parse_args()
    brain = Brain(args.checkpoint, args.kicks, esquiva=args.esquiva)
    env = GingaEnv(max_seconds=1e9, seed=0, skill="all", **references(args.variant))
    saved = {"qpos": [], "qvel": [], "phase": [], "bpm": [], "frame": [], "since": []}
    obs, _ = env.reset()
    env.choreo.kicks.level = args.size
    brain.reset()
    held = False  # a move's network was in charge at the last step
    while len(saved["qpos"]) < args.count:
        action = brain(env, obs)
        holds = brain.mover is not None and brain.since_kick < MOVE_HANDBACK
        if held and not holds and env.choreo.recover is None:
            state = {"qpos": env.d.qpos, "qvel": env.d.qvel, "phase": env.phase, "bpm": env.bpm, "frame": env.choreo.frame, "since": env.choreo.since_move}
            for key, value in state.items():
                saved[key].append(np.copy(value))
            if len(saved["qpos"]) % 250 == 0:
                print(f"{len(saved['qpos'])} hand-backs")
        held = holds
        obs, _, fell, late, _ = env.step(action)
        if fell or late:
            obs, _ = env.reset()
            env.choreo.kicks.level = args.size
            brain.reset()
            held = False
    np.savez(args.out, **{k: np.array(v) for k, v in saved.items()})
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
