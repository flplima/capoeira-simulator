"""Whether a kick can be read before the foot comes up: a small network that says, from what a player senses of the
other in one moment (sense.py: six points, where they are and how fast they move), that a kick of the other peaks
within LEAD seconds, and with which leg.

    uv run python tell.py --jogos 400 --out runs/tell1      # → tell.pt, and how early it reads a kick
    uv run python tell.py --senses runs/tell/senses.bin --out runs/tell2   # from jogos in physics (scripts/record-senses.ts)

The scripted player dodges once a foot of the other is FOOT_UP high, 0.3 to 0.5 s before the kick's peak; a dodge
takes 0.75 s to be at its lowest, so it arrives late. A kick winds up for 0.6 to 0.9 s before its foot leaves the
floor, and that is what the network reads. The jogos are played from the clips by the rules (teach_player.rules),
at no cost; the labels come from the kicker's own state. A network taught on those alone sees kicks everywhere in a
physics ginga, so the jogos the app's bodies play are recorded too (--senses) and it learns from them.
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
from torch import nn

from jogo_env import CHOICES, DECIDE, FEET, KICKS, JogoEnv
from roda import STEP
from sense import SIZE
from teach_player import FOOT_UP, NEAR, rules
from train import mlp

LEAD = 0.8  # s before a kick's peak from which it counts as coming
CLEAR = 1.0  # s after a kick's peak that are neither a kick coming nor a false alarm
ALARMS = 0.5  # false alarms a minute the threshold is set for
DT = DECIDE * STEP


def play(args: tuple[int, int]) -> dict:
    """Jogos played by the rules. Per decision and player: what it senses of the other, s until the other's kick
    peaks (inf outside a kick, negative after the peak), whether that kick is with the right leg, whether the rule's
    raised foot is seen, and the jogo."""
    seed, jogos = args
    env, rng = JogoEnv(seed), np.random.default_rng(seed)
    seen, until, right, foot, jogo = [], [], [], [], []
    for n in range(jogos):
        env.reset()
        rows, kicking, height, hips, over = [], [], [], [], False
        while not over:
            want = [rules(env, p) for p in (0, 1)]
            _, _, over = env.step(np.array([[rng.choice(len(CHOICES), p=w[: len(CHOICES)]), *w[len(CHOICES) :]] for w in want]))
            rows.append(np.array(env.seen))
            kicking.append([choreo.move in KICKS for choreo in env.roda.players])
            height.append([env.roda.points(p)[-2:, 1] for p in (0, 1)])
            hips.append([env.roda.d.qpos[p * env.roda.nq + 1] for p in (0, 1)])
        rows, kicking, height, hips = np.array(rows), np.array(kicking), np.array(height), np.array(hips)
        for p in (0, 1):
            other, left, leg = 1 - p, np.full(len(rows), np.inf), np.zeros(len(rows), bool)
            edges = np.flatnonzero(np.diff(np.r_[0, kicking[:, other], 0]))
            for start, end in zip(edges[::2], edges[1::2]):
                peak = start + int(height[start:end, other].max(1).argmax())
                left[start:end] = (peak - np.arange(start, end)) * DT
                leg[start:end] = height[peak, other, 1] > height[peak, other, 0]
            up = [(rows[:, p, at + 6] > 0) & (rows[:, p, at + 1] + hips[:, p] > FOOT_UP) & (np.hypot(rows[:, p, at], rows[:, p, at + 2]) < NEAR) for at in FEET]
            seen.append(rows[:, p])
            until.append(left)
            right.append(leg)
            foot.append(up[0] | up[1])
            jogo.append(np.full(len(rows), seed * 100000 + n * 2 + p))
    return {"seen": np.concatenate(seen), "until": np.concatenate(until), "right": np.concatenate(right), "foot": np.concatenate(foot), "jogo": np.concatenate(jogo)}


def recorded(path: str) -> dict:
    """The same as play() gives, from jogos in physics (scripts/record-senses.ts); the rule's raised foot is not
    kept there."""
    rows = np.fromfile(path, np.float32).reshape(-1, 4 + SIZE).astype(np.float64)
    rows = rows[np.argsort(rows[:, 0], kind="stable")]  # each player's jogo in one piece, in time
    until, right = np.full(len(rows), np.inf), np.zeros(len(rows), bool)
    for who in np.unique(rows[:, 0]):
        at = np.flatnonzero(rows[:, 0] == who)
        kicking, height = rows[at, 1] > 0, rows[at, 2:4]
        edges = np.flatnonzero(np.diff(np.r_[0, kicking, 0]))
        for start, end in zip(edges[::2], edges[1::2]):
            peak = start + int(height[start:end].max(1).argmax())
            until[at[start:end]] = (peak - np.arange(start, end)) * DT
            right[at[start:end]] = height[peak, 1] > height[peak, 0]
    return {"seen": rows[:, 4:], "until": until, "right": right, "foot": np.zeros(len(rows), bool), "jogo": rows[:, 0].astype(int)}


def leads(fires: np.ndarray, until: np.ndarray, jogo: np.ndarray) -> tuple[list[float], float]:
    """Per kick, s before its peak that `fires` first holds (nan if never before the peak); and the false alarms a
    minute: moments it starts to hold with no kick of the other under way."""
    kick = np.isfinite(until)
    starts = np.flatnonzero(kick & ~np.r_[False, kick[:-1]] | kick & (np.r_[-1, jogo[:-1]] != jogo))
    early = []
    for start in starts:
        end = start
        while end < len(kick) and kick[end] and jogo[end] == jogo[start]:
            end += 1
        span = np.flatnonzero(fires[start:end] & (until[start:end] >= 0))
        early.append(float(until[start + span[0]]) if len(span) else float("nan"))
    quiet = ~kick
    rising = fires & ~np.r_[False, fires[:-1]] & quiet
    return early, float(rising.sum() / (quiet.sum() * DT / 60))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/tell")
    parser.add_argument("--jogos", type=int, default=400)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--senses", help="jogos recorded in physics (scripts/record-senses.ts) to learn from, instead of clip-only ones")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.senses:
        data = recorded(args.senses)
        test = data["jogo"] // 2 % 4 == 3
    else:
        with mp.Pool(args.workers) as pool:
            parts = pool.map(play, [(seed, args.jogos // args.workers) for seed in range(args.workers)])
        data = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
        test = data["jogo"] // 100000 == args.workers - 1
    coming = (data["until"] >= 0) & (data["until"] <= LEAD)
    used = coming | ~np.isfinite(data["until"]) | (data["until"] > LEAD)  # the moments after a peak teach nothing
    mean, std = data["seen"][~test].mean(0), data["seen"][~test].std(0) + 1e-6
    x = torch.from_numpy(((data["seen"] - mean) / std).astype(np.float32))
    y, leg = torch.from_numpy(coming.astype(np.float32)), torch.from_numpy(data["right"].astype(np.float32))
    train = torch.from_numpy(np.flatnonzero(~test & used))
    net = mlp(SIZE, 2, hidden=(64, 64))
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    weight = torch.tensor(float((1 - y[train]).sum() / y[train].sum()))
    for _ in range(args.epochs):
        for idx in train[torch.randperm(len(train))].split(1024):
            logits = net(x[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(logits[:, 0], y[idx], pos_weight=weight)
            if y[idx].any():
                loss = loss + nn.functional.binary_cross_entropy_with_logits(logits[y[idx] > 0, 1], leg[idx][y[idx] > 0])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        score, side = torch.sigmoid(net(x[test])).numpy().T
    until, jogo, foot = data["until"][test], data["jogo"][test], data["foot"][test]
    # The lowest threshold that keeps the false alarms under ALARMS a minute.
    level = next(t for t in np.linspace(0.5, 0.999, 60) if leads(score > t, until, jogo)[1] <= ALARMS)
    report = {"moments": int(len(y)), "kicks": len(leads(score > level, until, jogo)[0]), "threshold": round(float(level), 3)}
    for name, fires in (("rule", foot), ("tell", score > level)):
        early, alarms = leads(fires, until, jogo)
        read = np.array(early)[~np.isnan(early)]
        report[name] = {"read": round(len(read) / len(early), 3), "lead_s": [round(float(q), 2) for q in np.percentile(read, [10, 50, 90])] if len(read) else [], "alarms_min": round(alarms, 2)}
    first = (score > level) & (until >= 0) & np.isfinite(until) & ~np.r_[False, (score > level)[:-1]]
    report["leg_right_at_first_word"] = round(float(((side > 0.5) == data["right"][test])[first].mean()), 3)
    torch.save({"net": net.state_dict(), "mean": mean, "std": std, "threshold": level, "lead": LEAD}, out / "tell.pt")
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
