"""A jogo for two players to learn in: two bodies played from their clips (roda.py), each player choosing what its
body does from what it senses of the other (sense.py).

Every DECIDE seconds each player picks one of CHOICES (go on in the ginga, duck, an esquiva to either side, or a
kick) and where its ginga walks (forward, sideways, turning). The bodies' own rules stay as the app's scripted
player has them (src/sim/player.ts): a move starts only from a rested ginga, a kick after standing still for a
moment, at the leg and entry choose.py found for the tempo, and only if the player keeps choosing a kick until it
starts (any other choice gives it up, as when the other kicks first), and an esquiva only where one stands from this moment
of the ginga, else a duck.

What a player earns: a kick that passes close to the other without touching it and that the other dodged (so it
pays to kick when the other can answer), a dodge started once the other's kick is under way (it has to read the
kick, not guess it), and more when that kick then passes close; both lose for a kick that touches, and a player
loses for a dodge started while the other is not kicking, for bodies inside each other, and for standing nearer or further than the jogo is played at.
"""

import json
from pathlib import Path

import mujoco
import numpy as np

from env_consts import DODGE_EDGE, DODGES, DUCK_DODGE
from env_reset import duck_joints
from roda import SENSED, STEP, Roda
from sense import PER_POINT, SIZE, Sense

KICKS = ["bencao", "ponteira", "queixada", "martelo", "meia-lua-de-frente", "joelhada"]  # the kicks the app plays
CHOICES = ["ginga", "duck", "esquiva:l", "esquiva:r", *KICKS]
ESQUIVAS = ["esquiva", "cocorinha"]  # how a player answers a kick, the first that stands
OWN = 8  # kicking, dodging, a kick waiting for its entry, standing still for a kick, rest, the other's turn, the ginga's phase (sine, cosine)
OBS = SIZE + OWN
NAV = 3  # forward, sideways, turn: each -1 to 1

DECIDE = 3  # control steps between two decisions (0.09 s)
EPISODE = 30.0  # s of jogo
REST = 2.0  # s of ginga after a move before the next
STILL = 1.5  # s standing still before a kick
ROAM = 0.2  # m/s, the fastest the ginga's triangle moves (src/sim/choreography.ts)
PACE = 0.35  # the share of that speed and of its turning a player walks at: moves started from a faster walk topple the body
SPIN = 1.15  # rad/s it turns at most, as the swing leg is in the air
TEMPOS = (66.0, 125.0)
APART = (1.4, 2.4)  # m between the players as a jogo starts
ASKEW = 0.4  # rad a player may face off the other as it starts

LIFTED = 0.45  # m: a foot of the other seen this high has left the ginga (its back step reaches 0.37 at the slow toques)
TURN = 3.5  # s the other's turn lasts once its foot was seen off the floor
AGAIN = 7.0  # s it lasts after the player's own kick, unless the other kicks meanwhile: the two take turns
FEET = [SENSED.index(f"foot_{side}") * PER_POINT for side in "lr"]
HIPS = SENSED.index("hips") * PER_POINT

CLOSE = 0.3  # m: a kick passing this near the other's body is a kick that asks for a dodge
DOWN = 0.55  # m: the other's hips this low are on the floor (matches src/sim/learned.ts)
KEEP = (1.84, 2.06)  # m between the hips that costs nothing (below 1.84 m kicks collide with dodges in physics)
# A dodge gives up the player's own next kick, so dodging a kick has to earn more than throwing one;
# close kicks have to outweigh the risk of a rare hit, else self-play stops kicking altogether.
EARN = {"close": 1.2, "dodged": 1.5, "hit": -3.0, "answer": 0.3, "idle": -0.3, "touch": -0.1, "apart": -0.15, "jerk": -0.15, "walk": -0.05}


class TellReader:
    """Frozen wind-up detector (ml/tell.py) evaluated in numpy so worker processes stay light."""

    def __init__(self, path: str):
        import torch

        saved = torch.load(path, weights_only=False)
        self.mean = np.asarray(saved["mean"], dtype=np.float64)
        self.std = np.asarray(saved["std"], dtype=np.float64)
        threshold = float(saved["threshold"])
        self.logit = float(np.log(threshold / (1.0 - threshold)))
        state = saved["net"]
        indices = sorted({int(k.split(".")[0]) for k in state if k.endswith(".weight")})
        self.layers = [
            (state[f"{i}.weight"].detach().cpu().numpy().astype(np.float64), state[f"{i}.bias"].detach().cpu().numpy().astype(np.float64))
            for i in indices
        ]

    def __call__(self, sensed: np.ndarray) -> str | None:
        x = (sensed - self.mean) / self.std
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.where(x < 0.0, np.expm1(x), x)
        return ("r" if x[1] > 0.0 else "l") if x[0] > self.logit else None


class JogoEnv:
    def __init__(
        self,
        seed: int | None = None,
        choices: str = "data/choices.json",
        tell: str | None = None,
        touch_penalty: float = EARN["touch"],
        keep: tuple[float, float] = KEEP,
    ):
        self.rng = np.random.default_rng(seed)
        self.roda = Roda()
        joints = duck_joints(mujoco.MjModel.from_xml_path("humanoid.xml"))
        for choreo in self.roda.players:
            choreo.legs, choreo.trunk, choreo.guard = joints
        self.choices = json.loads(Path(choices).read_text())
        self.tell = TellReader(tell) if tell else None
        self.touch_penalty = touch_penalty
        self.keep = keep
        self.senses = [Sense(p, int(self.rng.integers(2**31))) for p in (0, 1)]
        self.count = dict.fromkeys(["kicks", "close", "dodged", "hit", "wide", "dodges", "idle", "touching", "decisions", "apart"], 0.0)
        self.reset()

    def reset(self) -> np.ndarray:
        bpm, apart = self.rng.uniform(*TEMPOS), self.rng.uniform(*APART)
        self.roda.reset(apart, bpm, offset=self.rng.random(), phase=self.rng.random())
        for choreo in self.roda.players:
            choreo.frame[2] += self.rng.uniform(-ASKEW, ASKEW)
            choreo.duck_t = None
        self.roda.pose()
        self.since = [REST, REST]  # s of ginga since each player's last move
        self.prev_nav = np.zeros((2, NAV))
        self.wind: list[tuple[str, float] | None] = [None, None]  # the kick each stands still for, and for how long yet
        self.kick: list[dict | None] = [None, None]  # the kick each is in: the nearest it came, whether the other dodged
        self.turn = list(self.rng.uniform(TURN - AGAIN, TURN, 2))  # s since it was last the other's turn, for each player
        self.answers = [False, False]  # whether each player's last dodge started with the other's kick under way
        for sense in self.senses:
            sense.reset()
        self.seen = [sense.observe(self.roda) for sense in self.senses]
        return self.observe()

    def dodging(self, p: int) -> bool:
        choreo = self.roda.players[p]
        return choreo.duck_t is not None or choreo.move in DODGES

    def waiting(self, p: int) -> bool:
        """Whether the player's kick still waits for its moment of the ginga."""
        pending = self.roda.players[p].pending
        return pending is not None and pending[0] in KICKS

    def observe(self) -> np.ndarray:
        """Each player's inputs: what it senses of the other, then what its own body is doing."""
        rows = []
        for p, choreo in enumerate(self.roda.players):
            angle = 2 * np.pi * choreo.phase
            own = [choreo.move in KICKS, self.dodging(p), self.waiting(p), self.wind[p] is not None, min(self.since[p], REST) / REST, min(self.turn[p], TURN) / TURN, np.sin(angle), np.cos(angle)]
            rows.append(np.concatenate([self.seen[p], np.array(own, float)]))
        return np.array(rows)

    def _row(self, choreo, table: list, phase: float | None = None) -> dict:
        """A choices table's entry for the body's tempo and for the stretch of the ginga cycle it is in (or phase)."""
        choices = self.choices
        t = int(np.argmin([abs(x - choreo.bpm) for x in choices["tempos"]]))
        return table[t][int(((choreo.phase if phase is None else phase) % 1) * choices["bins"]) % choices["bins"]]

    def _dodge(self, p: int, toward: str) -> None:
        """An esquiva started at once to the side asked for if one stands there and half a stretch either side, else to the
        other; else a duck."""
        choreo = self.roda.players[p]
        for sides in (toward, "rl"):
            for move in ESQUIVAS:
                near = [self._row(choreo, self.choices["now"][move], choreo.phase + d) for d in (-DODGE_EDGE, DODGE_EDGE)]
                side = max(sides, key=lambda s: min(b[s] for b in near))
                if min(b[side] for b in near):
                    choreo.schedule(move, side, choreo.phase)
                    return
        choreo.duck(DUCK_DODGE)

    def _ask(self, p: int, choice: str, reward: np.ndarray) -> None:
        choreo = self.roda.players[p]
        held = self.wind[p] is not None or self.waiting(p)
        if held and choice not in KICKS:
            # A kick is held until it starts: any other choice gives it up.
            self.wind[p], choreo.pending, held = None, None, False
        if choice == "ginga" or self.since[p] < REST or held or choreo.busy:
            return
        if choice in KICKS:
            self.wind[p] = (choice, STILL)
            return
        if choice == "duck":
            choreo.duck(DUCK_DODGE)
        else:
            self._dodge(p, choice[-1])
        self.count["dodges"] += 1
        self.answers[p] = self.roda.players[1 - p].move in KICKS
        if not self.answers[p]:
            self.count["idle"] += 1
        reward[p] += EARN["answer" if self.answers[p] else "idle"]

    def _walk(self, p: int, nav: np.ndarray) -> None:
        """One control step of the player's feet: standing still for a kick, then asking for it; else walking, once
        rested (walking on the way back from a move topples the body)."""
        choreo = self.roda.players[p]
        self.since[p] = 0.0 if choreo.busy and not self.waiting(p) else self.since[p] + STEP
        if self.wind[p] is not None:
            move, left = self.wind[p]
            self.wind[p] = (move, left - STEP) if left > STEP else None
            if self.wind[p] is None and not choreo.busy:
                pick = self._row(choreo, self.choices["moves"][move])
                choreo.schedule(move, pick["side"], pick["entry"])
            return
        if choreo.busy or self.since[p] < REST:
            return
        forward, side, turn = PACE * np.clip(nav, -1.0, 1.0)
        x, z, yaw = choreo.frame
        speed = ROAM / max(np.hypot(forward, side), 1.0) * STEP
        choreo.frame = np.array([
            x + (np.sin(yaw) * forward + np.cos(yaw) * side) * speed,
            z + (np.cos(yaw) * forward - np.sin(yaw) * side) * speed,
            yaw + turn * SPIN * np.sin(2 * np.pi * choreo.phase) ** 2 * STEP,
        ])

    def _watch(self, reward: np.ndarray) -> None:
        """Follow each kick under way, and as it ends give both players what it earned."""
        for p, choreo in enumerate(self.roda.players):
            if choreo.move in KICKS:
                kick = self.kick[p] = self.kick[p] or {"nearest": np.inf, "dodged": False}
                kick["nearest"] = min(kick["nearest"], self.roda.gap(p)[0])
                kick["dodged"] |= self.dodging(1 - p) and self.answers[1 - p]
            elif self.kick[p]:
                kick, self.kick[p], self.turn[p] = self.kick[p], None, TURN - AGAIN
                self.count["kicks"] += 1
                if kick["nearest"] < 0:
                    self.count["hit"] += 1
                    reward += EARN["hit"]
                elif kick["nearest"] < CLOSE:
                    self.count["close"] += 1
                    self.count["dodged"] += kick["dodged"]
                    reward[p] += EARN["close"] * kick["dodged"]
                    reward[1 - p] += EARN["dodged"] * kick["dodged"]
                else:
                    self.count["wide"] += 1

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        """actions: per player, its choice (an index of CHOICES) then its NAV. Returns the players' inputs and
        rewards, and whether the jogo's time is up (the caller resets)."""
        reward, nq = np.zeros(2), self.roda.nq
        for p in (0, 1):
            choice = CHOICES[int(actions[p, 0])]
            if self.tell and not self.dodging(p):
                hips = self.roda.d.qpos[p * nq + 1]
                other_up = bool(self.seen[p][HIPS + 6]) and (self.seen[p][HIPS + 1] + hips > DOWN)
                if other_up:
                    coming = self.tell(self.seen[p])
                    if coming:
                        choice = f"esquiva:{coming}"
            self._ask(p, choice, reward)
        for _ in range(DECIDE):
            for p in (0, 1):
                self._walk(p, actions[p, 1:])
            self.roda.step()
            self.seen = [sense.observe(self.roda) for sense in self.senses]
            for p, seen in enumerate(self.seen):
                up = any(seen[at + 6] and seen[at + 1] + self.roda.d.qpos[p * nq + 1] > LIFTED for at in FEET)
                self.turn[p] = 0.0 if up else self.turn[p] + STEP
            self._watch(reward)
        apart = float(np.linalg.norm(self.roda.d.qpos[[0, 2]] - self.roda.d.qpos[[nq, nq + 2]]))
        nav = np.clip(actions[:, 1:], -1.0, 1.0)
        reward += EARN["jerk"] * np.sum((nav - self.prev_nav) ** 2, axis=1) + EARN["walk"] * np.sum(nav ** 2, axis=1)
        self.prev_nav = nav
        reward += EARN["apart"] * (max(self.keep[0] - apart, 0.0) + max(apart - self.keep[1], 0.0))
        if (self.tell or not any(self.kick)) and self.roda.touching():
            self.count["touching"] += 1
            reward += self.touch_penalty
        self.count["decisions"] += 1
        self.count["apart"] += apart
        return self.observe(), reward, self.roda.time >= EPISODE

    def tally(self) -> dict:
        """What happened since the last call, and start counting again."""
        count, self.count = self.count, dict.fromkeys(self.count, 0.0)
        return count


def summary(count: dict) -> dict:
    """Counts of one or more jogos as rates: kicks and dodges a minute, the share of dodges with no kick under way, how the kicks ended, the share of kicks that
    asked for a dodge and got one started after them, the share of the time the bodies were in each other, and the mean distance."""
    minutes = max(count["decisions"], 1) * DECIDE * STEP / 60
    kicks, asked = max(count["kicks"], 1), max(count["close"] + count["hit"], 1)
    return {
        "kicks_min": round(count["kicks"] / minutes, 2),
        "dodges_min": round(count["dodges"] / minutes, 2),
        "idle": round(count["idle"] / max(count["dodges"], 1), 3),
        "close": round(count["close"] / kicks, 3),
        "hit": round(count["hit"] / kicks, 3),
        "wide": round(count["wide"] / kicks, 3),
        "dodged": round(count["dodged"] / asked, 3),
        "touching": round(count["touching"] / max(count["decisions"], 1), 3),
        "apart": round(count["apart"] / max(count["decisions"], 1), 2),
    }
