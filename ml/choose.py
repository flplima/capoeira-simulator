"""Learn when and with which leg to answer a kick request, from simulated trials.

    uv run python choose.py runs/expert_ginga/last.pt --kicks runs/expert_kicks/last.pt   # → data/choices.json
    uv run python choose.py ... --only martelo --legs martelo:l:110   # one move, left leg only from 110 bpm
    (--legs meia-lua-de-frente:r:-96: the right leg only up to 96 bpm; 60-96 from 60 to 96)

A kick can start from the base with either leg back, on the exact base or
a little before it (ENTRY_WINDOW, ENTRY_LATE). Which start is best depends on where in
the ginga the request arrives and on the tempo: waiting costs time, an early
or late entry can cost balance. So for every move, tempo and moment of the
request, the trained policy tries every leg and entry in simulation, from a
settled ginga, at that tempo and a little slower and faster, and the start that scores best — stays up, tracks the kick
well, answers soon — is kept. The browser looks the answer up.

A dodge is also tried started at once, at every moment: the side that stands is kept (`now`), for a
player who cannot wait for the base.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from brain import Brain
from env import GingaEnv
from env_consts import references
from env_consts import DODGES, ENTRY_CENTRE, ENTRY_LATE, ENTRY_WINDOW, FRAME_SKIP, KICK_MOVES, MAX_BPM, MIN_BPM

TEMPOS = [60.0, 78.0, 96.0, 114.0, 130.0]
BINS = 16  # request moments per ginga cycle
OFFSETS = np.linspace(-ENTRY_WINDOW, ENTRY_LATE, 3)  # starts the networks practised: the ponteira 0.1 after its base fell 4 of 4
WAIT_COST = 0.15  # score lost per second of waiting
AFTER = 2.0  # s of ginga after the kick that must stay upright too: the left-leg meia-lua-de-frente on its base fell
# 1.4–1.7 s after it in 5 of about 17 jogo kicks at 72 bpm, all standing 1 s after it
AROUND = (-6.0, 0.0, 6.0)  # bpm around each tempo a start is also tried at: it counts for its worst try
# Starts that stand from a ginga alone but topple the body in the app's jogos (two bodies, scripts/measure-jogo.ts),
# and the start of the same leg that stood there instead: move, leg, entries, the entry used for them, and the rows
# (bpm). The left ponteira at 0.4/0.45 started all 6 of its falls at 72 bpm in 720 jogos per player type and both
# 90 bpm learned falls in 720 jogos (while 0.5 took 90 bpm learned falls to 0/240 and cut touches 28 -> 9; 114 bpm
# keeps 0.45, where 0.5 fell 1/15 at 108 and +2 across 480 jogos); the right meia-lua-de-frente at 0.95, asked for
# between 0.875 and 0.94 of the cycle, started 4 of its 5, and 0.9 took its falls at 72 bpm from 3 to 1 (0.0 from 3
# to 2); the right joelhada at 0.9 started all 3 learned falls at 120 bpm in 4 seed sets (and fell 56/98 on recorded
# starts), and 0.0 — which 130 bpm already picks — took them to 0 (0/98 on recorded starts, 120 bpm falls 6 -> 2);
# the left queixada at 0.4 fell at 90 bpm while 0.5 stood across 960 jogos. Watching 4 s after the kick instead of
# AFTER did not find them, and 0.9 is a start this table does not try from there.
JOGO_ENTRIES = [
    ("ponteira", "l", (0.4, 0.45), 0.5, 60, 96),
    ("meia-lua-de-frente", "r", (0.95,), 0.9, 60, 114),
    ("joelhada", "r", (0.9, 0.95), 0.0, 114, 130),
    ("queixada", "l", (0.4,), 0.5, 96, 96),
    ("martelo", "l", (0.5,), 0.4, 114, 130),
    ("joelhada", "l", (0.5,), 0.4, 114, 130),
    ("esquiva-baixa", "l", (0.4,), 0.45, 60, 130),
    ("esquiva-baixa", "r", (0.0,), 0.9, 60, 130),
]
# The legs a kick keeps to over a range of tempos for the same reason (move:side:bpm, as --legs, which adds to them):
# the right martelo and queixada at 114-130 bpm (ba0def5), the right ponteira from 90 bpm up (89cecc5 at 120; at 90
# it fell at 0.9 and 3 more times at 0.0 while the left stood 0/480), the left meia-lua-de-frente at 72 (b68db26),
# and the left bencao at 96 bpm (0.45 fell in OOS seed=6054 and 0.50 fell 3/240 in OOS learned 90 bpm while right
# bencao stood 180/180 across 0.90/0.95/0.00); right joelhada at 114-130 bpm (0.00 fell in seeds 4015 & 4053 at 120
# bpm, and left joelhada at 0.50 fell in seed 4026, while left joelhada at 0.40/0.45 stood 0/240).
JOGO_LEGS = ["martelo:l:110", "queixada:l:110", "ponteira:l:90", "joelhada:l:110", "meia-lua-de-frente:r:-96", "bencao:r:90-100"]
# Immediate dodge bins (`now`) that stand alone in choose.py but topple in two-body jogos: (move, side, bpm, bins).
# Left cocorinha at 78 bpm bin 6 (0.431-0.436) and 114 bpm bins 7-8 (0.490-0.505) caused all 5/5 falls in 720
# early-AI jogos; dropping them took all 4 affected shards (240 jogos) from 5 -> 0 falls with 99.90% dodged.
JOGO_NOW = [
    ("cocorinha", "l", 78, (6,)),
    ("cocorinha", "l", 114, (7, 8)),
]
ENTRY_FALLS = 0.05  # a leg and entry whose tries at any one tempo near a row's, from every request moment, fall more often than this is not used there


def tempo_range(rule: str) -> tuple[float, float]:
    """The tempos a --legs rule covers: "110" from 110 up, "lo-hi" between them, either end open when left out."""
    if "-" not in rule:
        return float(rule), np.inf
    lo, hi = rule.split("-")
    return float(lo or -np.inf), float(hi or np.inf)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--kicks", help="kick network, then move=checkpoint for a kick with its own (brain.kick_networks)")
    parser.add_argument("--esquiva", help="esquiva network")
    parser.add_argument("--out", default="data/choices.json")
    parser.add_argument("--size", type=int, help="kick size level (kicks.py AMPLITUDES index; default the full kick)")
    parser.add_argument("--at-once", action="store_true", help="only the dodges' table of starts at once; every move keeps its choices")
    parser.add_argument("--only", help="comma-separated moves to choose for; the others keep their choices")
    parser.add_argument("--legs", action="append", default=[], help="move:side:bpm, besides JOGO_LEGS: that move kicks only with that leg from that tempo up (e.g. martelo:l:110), or within lo-hi (either may be left out)")
    parser.add_argument("--variant", default="", help="a set of references under trial (env_consts.references; default: the shipped ones)")
    args = parser.parse_args()
    brain = Brain(args.checkpoint, args.kicks, esquiva=args.esquiva)
    moves = (KICK_MOVES if args.kicks else []) + (DODGES if args.esquiva else [])
    if args.only:
        moves = [move for move in moves if move in args.only.split(",")]
    legs = {move: (side, *tempo_range(bpm)) for move, side, bpm in (rule.split(":") for rule in JOGO_LEGS + args.legs)}
    env = GingaEnv(max_seconds=1e9, seed=0, **references(args.variant))
    m, d = env.m, env.d
    if args.size is not None:
        env.choreo.kicks.level = args.size

    def policy_step() -> tuple[float, bool]:
        action = brain(env, env._observe())
        env.act(action)
        mujoco.mj_step(m, d, nstep=FRAME_SKIP)
        env.choreo.advance(env.control_dt)
        reward, _ = env._reward()
        fallen = env.low(env.ref_data) or env._contacts()[1]  # (_reward left the reference's kinematics in ref_data)
        return reward, fallen

    def at_once(move: str, side: str, phase: float, tempo: float) -> float:
        """How well a move started at once at this moment of a settled ginga goes: 0 when the body falls."""
        env.reset(options={"phase": phase, "bpm": tempo, "moves": False})
        brain.reset()
        for _ in range(int(round(env.ref.period(tempo) / env.control_dt))):
            policy_step()
        env.choreo.schedule(move, side, env.choreo.phase)
        rewards, after = [], None
        for step in range(int((env.choreo.kicks.duration(move) + 0.5 + AFTER) / env.control_dt)):
            reward, fallen = policy_step()
            if fallen:
                return 0.0
            if env.choreo.move is not None:
                rewards.append(reward)
            elif rewards and after is None:
                after = step
            if after is not None and step - after > AFTER / env.control_dt:
                break
        return float(np.mean(rewards)) if rewards else 0.0

    # Moves without a network this time keep the choices they had.
    old = json.loads(Path(args.out).read_text()) if Path(args.out).exists() else {}
    table: dict = {"tempos": TEMPOS, "bins": BINS, "moves": old.get("moves", {}) if old.get("tempos") == TEMPOS and old.get("bins") == BINS else {}}
    for move in [] if args.at_once else moves:
        rows = []
        for bpm in TEMPOS:
            worsts = []
            tries: dict[tuple[str, float, float], int] = {}
            falls: dict[tuple[str, float, float], int] = {}
            for b in range(BINS):
                request = b / BINS
                side_only, from_bpm, to_bpm = legs.get(move, ("lr", np.inf, np.inf))
                worst: dict[tuple[str, float], float] = {}
                for near in AROUND:
                    tempo = float(np.clip(bpm + near, MIN_BPM, MAX_BPM))
                    # A settled ginga arriving at the request moment: start a cycle earlier.
                    env.reset(options={"phase": request, "bpm": tempo, "moves": False})
                    brain.reset()
                    warmup = [policy_step()[1] for _ in range(int(round(env.ref.period(tempo) / env.control_dt)))]
                    if any(warmup):
                        continue  # the ginga fell before any kick (at 60 bpm, once in 16 moments): no start's fault
                    env.phase = request
                    saved = (d.qpos.copy(), d.qvel.copy(), d.act.copy(), d.time)
                    since = brain.since_kick
                    for side in side_only if from_bpm <= bpm <= to_bpm else "lr":
                        for offset in OFFSETS:
                            d.qpos[:], d.qvel[:], d.act[:] = saved[0], saved[1], saved[2]
                            d.time = saved[3]
                            mujoco.mj_forward(m, d)
                            env.choreo.move, env.choreo.phase = None, request
                            env.choreo.frame[:] = 0.0
                            env.choreo.anchor[:] = 0.0
                            brain.since_kick = since
                            brain.mover = None
                            entry = (ENTRY_CENTRE[side] + offset) % 1.0
                            if (entry - request) % 1.0 < 1 / BINS:
                                continue  # a request later in this stretch of the cycle would already be past it
                            env.choreo.schedule(move, side, entry)
                            wait = ((entry - request) % 1.0) * env.ref.period(tempo)
                            rewards, fell, steps = [], False, 0
                            limit = int((wait + env.choreo.kicks.duration(move) + 0.5 + AFTER) / env.control_dt)
                            after = None
                            while steps < limit:
                                reward, fallen = policy_step()
                                steps += 1
                                if env.choreo.move is not None:
                                    rewards.append(reward)
                                elif rewards and after is None:
                                    after = steps
                                if fallen:
                                    fell = True
                                    break
                                if after is not None and steps - after > AFTER / env.control_dt:
                                    break
                            quality = float(np.mean(rewards)) if rewards and not fell else 0.0
                            worst[side, entry] = min(worst.get((side, entry), np.inf), quality)
                            tries[side, entry, near] = tries.get((side, entry, near), 0) + 1
                            falls[side, entry, near] = falls.get((side, entry, near), 0) + fell
                worsts.append(worst)
            # A start that falls often is fragile even at the request moments where its few tries stood: the
            # right-leg meia-lua-de-frente on the base (entry 0) fell in 7 of 20 tries at 120 bpm, yet won the last
            # moment of the cycle, where it waits least (0.998), and fell in half the jogo's kicks started there.
            # Each tempo counts alone: the app plays this row up to the next one's, and the left-leg
            # meia-lua-de-frente at 0.4 stood at 108 and 114 bpm but fell in 6 of 30 tries at 120 (and 2 of 7 in jogos).
            shaky = {key for key in tries if falls[key] > ENTRY_FALLS * tries[key]}
            fragile = {(side, entry) for side, entry, _ in shaky}
            if shaky:
                print(f"{move:8s} {bpm:5.0f} bpm  not using " + ", ".join(f"{side} {entry:.2f} ({falls[side, entry, near]}/{tries[side, entry, near]} fell at {bpm + near:.0f})" for side, entry, near in sorted(shaky)))
            row = []
            for b, worst in enumerate(worsts):
                request = b / BINS
                steady = {key: quality for key, quality in worst.items() if key not in fragile} or worst
                best = None
                for (side, entry), quality in steady.items():
                    wait = ((entry - request) % 1.0) * env.ref.period(bpm)
                    score = quality - WAIT_COST * wait
                    if best is None or score > best["score"]:
                        best = {"side": side, "entry": round(float(entry), 4), "score": round(score, 4), "quality": round(quality, 4), "wait": round(wait, 3)}
                for name, side, entries, instead, lo, hi in JOGO_ENTRIES:
                    if best and name == move and lo <= bpm <= hi and best["side"] == side and best["entry"] in entries:
                        wait = ((instead - request) % 1.0) * env.ref.period(bpm)
                        best = {**best, "entry": instead, "score": round(best["quality"] - WAIT_COST * wait, 4), "wait": round(wait, 3)}
                row.append(best)
            rows.append(row)
            sides = "".join(c["side"] for c in row)
            print(f"{move:8s} {bpm:5.0f} bpm  legs by request moment: {sides}  mean quality {np.mean([c['quality'] for c in row]):.2f}")
        table["moves"][move] = rows
    # A dodge cannot always wait for its base: how well it goes on each side when it starts at once, at each moment
    # (0: the body falls).
    table["now"] = old.get("now", {}) if table["moves"] else {}
    for move in (move for move in moves if move in DODGES):
        rows = []
        for bpm in TEMPOS:
            tempos = [float(np.clip(bpm + near, MIN_BPM, MAX_BPM)) for near in AROUND]
            row = []
            for b in range(BINS):
                row.append({side: round(min(at_once(move, side, (b + part) / BINS, tempo) for tempo in tempos for part in (0.0, 0.5)), 4) for side in "rl"})
            # A start counts only where it also stands at both neighbouring moments: at the edge of a stretch that
            # stands, the tries passed by luck (the esquiva at 120 bpm fell 3 of 9 and 3 of 11 at two such moments).
            row = [{side: c[side] if row[b - 1][side] and row[(b + 1) % BINS][side] else 0.0 for side in "rl"} for b, c in enumerate(row)]
            for name, side, target_bpm, blocked in JOGO_NOW:
                if name == move and bpm == target_bpm:
                    for b in blocked:
                        row[b][side] = 0.0
            rows.append(row)
            for side in "rl":
                print(f"{move:8s} {bpm:5.0f} bpm  at once to the {side}, by moment: {''.join(side if c[side] else '-' for c in row)}")
        table["now"][move] = rows
    json.dump(table, open(args.out, "w"), indent=1)
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
