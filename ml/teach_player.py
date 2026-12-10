"""Teach the player network the rules of the app's scripted player (src/sim/player.ts) by imitation, so self-play
(train_player.py) starts from a player that already reads a kick instead of having to find that out.

    uv run python teach_player.py --out runs/player_taught      # → last.pt, for train_player.py --init
    uv run python teach_player.py --rules --minutes 10          # how the rules themselves play
    uv run python teach_player.py --tell runs/tell/tell.pt --out runs/player_tell   # the rules dodge on the tell network's word

The rules: keep APART from the other, facing it, going around it; dodge to the side of a foot of the other that
comes up within reach; from a rested ginga, placed, once the other's turn is over, ask for a kick now and then and hold it until it
starts, unless the other's foot leaves the floor first, or it goes down or out of reach. They
have no memory, so the network can learn them from its own inputs. After a first round played by the rules, the
network plays half of the jogos and the rules say what they would have done there (DAgger).
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

import jogo_env
from jogo_env import CHOICES, DECIDE, KICKS, REST, TURN, JogoEnv, summary
from roda import STEP
from sense import SIZE
from train import RunningNorm, mlp
from train_player import Player, save

APART = 1.8  # m between the hips the player keeps
PLACED = (0.15, 0.5)  # m off APART and rad off facing the other within which it kicks
REACH = 0.3  # m off APART within which a kick asked for is still held
DOWN = 0.55  # m: the other's hips this low are in a dodge or on the floor, and it is not kicked at
FOOT_UP = 0.5  # m: a foot of the other this high and within NEAR is a kick coming
NEAR = 1.5  # m on the floor from the player's hips
WAIT = 2.5  # s a placed, rested player waits for its kick, on average
WALK = 4.0  # how hard it walks for each m it is off
CIRCLE = 1.0  # how hard it steps sideways around the other

FEET = dict(zip("lr", jogo_env.FEET))
TELL: dict = {}  # the network that reads a kick in its wind-up (tell.py), when the rules dodge on its word


def told(seen: np.ndarray) -> str | None:
    """The leg a kick of the other is coming with, as the tell network reads it; None if it reads none."""
    if not TELL:
        return None
    with torch.no_grad():
        word, right = torch.sigmoid(TELL["net"](torch.from_numpy(((seen - TELL["mean"]) / TELL["std"]).astype(np.float32))[None]))[0]
    return ("r" if right > 0.5 else "l") if word > TELL["threshold"] else None


def rules(env: JogoEnv, p: int) -> np.ndarray:
    """What the rules do as player p: how likely each of CHOICES is, then where the ginga walks."""
    seen, choreo, nq = env.seen[p], env.roda.players[p], env.roda.nq
    hips = env.roda.d.qpos[p * nq + 1]
    raised = lambda height: next((s for s, at in FEET.items() if seen[at + 6] and seen[at + 1] + hips > height and np.hypot(seen[at], seen[at + 2]) < NEAR), None)
    x, z, yaw = choreo.frame
    other = env.roda.d.qpos[[(1 - p) * nq, (1 - p) * nq + 2]]
    to, distance = other - (x, z), float(np.linalg.norm(other - env.roda.d.qpos[[p * nq, p * nq + 2]]))
    bearing = (np.arctan2(to[0], to[1]) - yaw + np.pi) % (2 * np.pi) - np.pi
    likely = np.zeros(len(CHOICES))
    foot = raised(FOOT_UP) or (None if env.dodging(p) else told(seen))
    held, mine = env.wind[p] is not None or env.waiting(p), env.turn[p] >= TURN
    placed = abs(distance - APART) < PLACED[0] and abs(bearing) < PLACED[1]
    up = seen[jogo_env.HIPS + 6] and seen[jogo_env.HIPS + 1] + hips > DOWN
    if foot:
        likely[CHOICES.index(f"esquiva:{foot}")] = 1.0
    elif mine and up and (abs(distance - APART) < REACH if held else env.since[p] >= REST and not choreo.busy and placed):
        # A kick asked for is held until it starts, while the other stays up and in reach; a new one comes now and then.
        likely[[CHOICES.index(kick) for kick in KICKS]] = (1.0 if held else DECIDE * STEP / WAIT) / len(KICKS)
    likely[0] = 1.0 - likely.sum()
    return np.concatenate([likely, np.clip([WALK * (distance - APART), CIRCLE, bearing], -1.0, 1.0)])


def play(seed: int, decisions: int, taught: dict | None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Jogos of `decisions` decisions: every moment's inputs and what the rules do there, and how the jogos
    went. With a network, it plays half of the jogos in the rules' place."""
    env, rng = JogoEnv(seed), np.random.default_rng(seed)
    if taught:
        player, norm = Player(), RunningNorm(len(taught["mean"]))
        player.load_state_dict(taught["player"])
        norm.mean, norm.var = taught["mean"], taught["var"]
    inputs, wanted, obs, network = [], [], env.observe(), False
    for _ in range(decisions):
        want = np.stack([rules(env, p) for p in (0, 1)])
        if network:
            with torch.no_grad():
                act = player.act(torch.from_numpy(norm(obs).astype(np.float32)))[0].numpy()
        else:
            act = np.array([[rng.choice(len(CHOICES), p=w[: len(CHOICES)]), *w[len(CHOICES) :]] for w in want])
        inputs.append(obs)
        wanted.append(want)
        obs, _, over = env.step(act)
        if over:
            obs, network = env.reset(), bool(taught) and rng.random() < 0.5
    return np.concatenate(inputs), np.concatenate(wanted), env.tally()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/player_taught")
    parser.add_argument("--tell", help="a tell network (tell.py): the rules dodge as soon as it reads a kick coming, before the foot is up")
    parser.add_argument("--apart", type=float, default=APART, help="m between the hips the rules keep (a trial of a closer jogo)")
    parser.add_argument("--rules", action="store_true", help="play --minutes of jogos by the rules and say how they went, instead of teaching")
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--decisions", type=int, default=6000, help="per worker and round")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=4, help="over everything gathered so far, each round")
    args = parser.parse_args()
    globals()["APART"] = args.apart
    if args.tell:
        saved = torch.load(args.tell, weights_only=False)
        TELL.update(saved, net=mlp(SIZE, 2, hidden=(64, 64)))
        TELL["net"].load_state_dict(saved["net"])
    if args.rules:
        print(json.dumps(summary(play(1000, round(args.minutes * 60 / (DECIDE * STEP)), None)[2])))
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    player = Player()
    norm = RunningNorm(player.actor[0].in_features)
    optimizer = torch.optim.Adam(player.actor.parameters(), lr=1e-3)
    inputs, wanted, n = [], [], len(CHOICES)
    with mp.Pool(args.workers) as pool, open(out / "teach.jsonl", "a") as log:
        for r in range(args.rounds):
            taught = {"player": player.state_dict(), "mean": norm.mean, "var": norm.var} if r else None
            parts = pool.starmap(play, [(r * args.workers + w, args.decisions, taught) for w in range(args.workers)])
            inputs += [part[0] for part in parts]
            wanted += [part[1] for part in parts]
            if not r:
                norm.update(np.concatenate(inputs))
            x = torch.from_numpy(norm(np.concatenate(inputs)).astype(np.float32))
            y = torch.from_numpy(np.concatenate(wanted).astype(np.float32))
            for _ in range(args.epochs):
                for idx in torch.randperm(len(x)).split(1024):
                    got = player.actor(x[idx])
                    choice = -(y[idx, :n] * torch.log_softmax(got[:, :n], dim=1)).sum(1).mean()
                    walk = (got[:, n:] - y[idx, n:]).pow(2).mean()
                    optimizer.zero_grad()
                    (choice + walk).backward()
                    optimizer.step()
            count = {key: sum(part[2][key] for part in parts) for key in parts[0][2]}
            line = {"round": r, "moments": len(x), "choice": round(choice.item(), 4), "walk": round(walk.item(), 4), **summary(count)}
            log.write(json.dumps(line) + "\n")
            log.flush()
            save(out / "last.pt", player, norm)


if __name__ == "__main__":
    main()
