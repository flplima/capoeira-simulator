"""Two bodies in one roda, played from their clips without physics.

Each player is a Choreography (the ginga at the berimbau's tempo, kicks and esquivas scheduled into it) placed on
the floor facing the other. Every step both references are posed in one MuJoCo model that holds the two bodies,
so the distance between a kicking leg and the other body, and whether the two touch, come from the same shapes
the physics collides. It is what a player network trains against (the bodies' own networks play the moves in the
app), and what clears.py measures the kicks and esquivas with.
"""

import mujoco
import numpy as np

from env_choreo import Choreography
from env_clips import Floor, Kicks, Reference
from env_consts import FRAME_SKIP

STEP = FRAME_SKIP * 0.002  # s, the bodies' control step
SENSED = ["head", "hand_l", "hand_r", "hips", "foot_l", "foot_r"]  # what a player sees of the other (sense.py)
TRUNK = ["head", "neck", "chest", "spine", "hips"]  # where a kick is a threat
PREFIX = ["", "b_"]  # the second body's names in the model


def two_bodies(xml: str) -> mujoco.MjModel:
    """The body's model with a second body beside it, its names prefixed b_."""
    spec = mujoco.MjSpec.from_file(xml)
    spec.attach(mujoco.MjSpec.from_file(xml), prefix=PREFIX[1], frame=spec.worldbody.add_frame())
    return spec.compile()


class Roda:
    def __init__(
        self,
        apart: float = 1.2,
        bpm: float = 90.0,
        offset: float = 0.5,
        xml: str = "humanoid.xml",
        reference: str = "data/ginga_ref.npz",
        kicks: str = "data/kicks.npz",
        esquiva: str = "data/esquiva.npz",
        floor: str = "data/floor.npz",
    ):
        """apart: m between the two triangles' centres; offset: how far the second player's ginga runs ahead of the
        first's, in cycles (0.5: one is the other's mirror image)."""
        one = mujoco.MjModel.from_xml_path(xml)
        clips = Reference(reference, one), Kicks([kicks, esquiva], one), Floor(floor, one)
        self.m = two_bodies(xml)
        self.d = mujoco.MjData(self.m)
        self.nq = one.nq
        self.players = [Choreography(*clips), Choreography(*clips)]
        geoms = [[self.m.geom(i).name for i in range(self.m.ngeom) if self.m.geom(i).name.startswith("b_") == bool(p)] for p in (0, 1)]
        self.body = [[self.m.geom(n).id for n in names if not n.endswith("floor")] for names in geoms]
        self.owner = {g: p for p in (0, 1) for g in self.body[p]}
        self.sensed = [[self.m.geom(PREFIX[p] + n).id for n in SENSED] for p in (0, 1)]
        self.trunk = [[self.m.geom(PREFIX[p] + n).id for n in TRUNK] for p in (0, 1)]
        self.leg = {(p, s): [self.m.geom(f"{PREFIX[p]}{part}_{s}").id for part in ("thigh", "shin", "foot")] for p in (0, 1) for s in "lr"}
        self.head = [self.m.body(PREFIX[p] + "head").id for p in (0, 1)]
        self.reset(apart, bpm, offset)

    def reset(self, apart: float, bpm: float, offset: float = 0.5, phase: float = 0.0) -> None:
        self.time, self.bpm = 0.0, bpm
        for p, choreo in enumerate(self.players):
            choreo.frame = np.array([0.0, (p - 0.5) * apart, p * np.pi])
            choreo.phase, choreo.bpm = (phase + p * offset) % 1.0, bpm
            choreo.move, choreo.pending, choreo.recover, choreo.since_move = None, None, None, np.inf
        self.pose()

    def pose(self) -> None:
        for p, choreo in enumerate(self.players):
            self.d.qpos[p * self.nq : (p + 1) * self.nq] = choreo.target(0.0)[0]
        mujoco.mj_kinematics(self.m, self.d)

    def step(self) -> None:
        self.time += STEP
        for choreo in self.players:
            choreo.advance(STEP)
        self.pose()

    @property
    def beat(self) -> float:
        """The berimbau's beats since the start: it keeps time while a kick holds a ginga still."""
        return self.time * self.bpm / 60.0

    def points(self, p: int) -> np.ndarray:
        """Player p's head, hands, hips and feet in the world (SENSED, 3)."""
        return self.d.geom_xpos[self.sensed[p]].copy()

    def eyes(self, p: int) -> tuple[np.ndarray, np.ndarray]:
        """Where player p's head is and the way its face points."""
        return self.d.geom_xpos[self.sensed[p][0]].copy(), self.d.xmat[self.head[p]].reshape(3, 3)[:, 2].copy()

    def _nearest(self, mine: list[int], theirs: list[int]) -> float:
        return min(mujoco.mj_geomDistance(self.m, self.d, a, b, 1.0, None) for a in mine for b in theirs)

    def gap(self, p: int) -> tuple[float, float] | None:
        """While player p kicks: m between its kicking leg and the other's body, and the other's head and trunk
        (negative: through it). A move's side is the leg that kicks."""
        choreo = self.players[p]
        if choreo.move is None:
            return None
        leg = self.leg[p, choreo.side]
        return self._nearest(leg, self.body[1 - p]), self._nearest(leg, self.trunk[1 - p])

    def touching(self) -> bool:
        """Whether the two bodies are in each other anywhere."""
        mujoco.mj_collision(self.m, self.d)
        pairs = self.d.contact.geom[: self.d.ncon]
        return any(self.owner.get(int(a), -1) + self.owner.get(int(b), -1) == 1 for a, b in pairs)
