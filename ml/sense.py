"""What a player perceives of the other, as a person in the roda would: where the other's head, hands, hips and
feet are and how they move, from its own body, only what its eyes can see, a moment late and not exactly.
The move the other chose is never told: it has to be read from the body."""

from collections import deque

import numpy as np

from env_consts import tempo_input
from env_math import yaw_matrix, yaw_of
from roda import SENSED, STEP, Roda

DELAY = 0.2  # s from the other moving to the player perceiving it
FIELD = np.radians(200.0)  # the eyes' field of view, around the way the face points
NOISE = 0.02  # m, standard deviation of each perceived point
PER_POINT = 7  # position (3) and velocity (3) as the player's hips face, then whether it is seen
SIZE = len(SENSED) * PER_POINT + 3  # then the tempo and the berimbau's beat (sine, cosine)


class Sense:
    def __init__(self, me: int, seed: int | None = None, delay: float = DELAY, field: float = FIELD, noise: float = NOISE):
        self.me, self.field, self.noise = me, field, noise
        self.lag = max(round(delay / STEP), 1)
        self.rng = np.random.default_rng(seed)
        self.seen: deque[np.ndarray] = deque(maxlen=self.lag + 1)

    def reset(self) -> None:
        self.seen.clear()

    def observe(self, roda: Roda) -> np.ndarray:
        """Call once a step. Points outside the field of view read zero, with their seen flag off."""
        self.seen.append(roda.points(1 - self.me))
        then, after = self.seen[0], self.seen[min(1, len(self.seen) - 1)]  # `lag` steps ago, and the step after it
        eye, face = roda.eyes(self.me)
        to = after - eye
        cos = to @ face / np.maximum(np.linalg.norm(to, axis=1), 1e-9)
        visible = cos >= np.cos(self.field / 2)
        root = roda.d.qpos[self.me * roda.nq : self.me * roda.nq + 7]
        turn = yaw_matrix(yaw_of(root[3:7]))
        where = (after - root[:3] + self.rng.normal(0.0, self.noise, after.shape)) @ turn.T
        speed = ((after - then) / STEP) @ turn.T
        per_point = np.concatenate([where, speed, np.ones((len(SENSED), 1))], axis=1) * visible[:, None]
        beat = 2 * np.pi * roda.beat
        return np.concatenate([per_point.ravel(), [tempo_input(roda.bpm), np.sin(beat), np.cos(beat)]])
