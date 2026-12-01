"""The kicks taken from a video instead of the keyframes (kicks.py builds them): the clips, how they are cut
and how the kicking foot leaves, lands and steps back to the ginga's base."""

import mujoco
import numpy as np

from env_math import quat_mul, yaw_of
from plant_ik import SOLE
from reference import d, m

OFF_FLOOR = 0.15  # m: a video clip's kicking foot this high, heel and toe on average, has left the floor
# A video kick starts and lands with the feet side by side, not one behind. Its foot leaves the back corner
# VIDEO_LEAVES s before the clip's lifts, to come beside the other first: swept from behind straight into the
# chamber, the leg gives the body three times the video's spin about the vertical, more than one foot's friction
# can stop. It lands when the clip lands it, to the side as the clip does but LAND_WIDTH as wide (the video's
# 1 m stance takes this body's hips down to 0.66 m), the hips held up until it is down (dropped on one leg, the
# body falls with them) and sinking on two feet over LAND_SINK s, and the pose holds
# VIDEO_SETTLE s with both feet down; then the foot steps back to its corner over VIDEO_STEP s, arcing
# STEP_CLEARANCE high, while the pose returns to the base. Pulled straight to the corner instead, the foot swings
# past the support leg onto a narrow base and the body tips over the support foot. The pose is the base's while
# the foot is on its corner: the clip's wide stance on the triangle's feet bows the trunk 60° and rolls the
# support foot onto its edge.
VIDEO_LEAVES, VIDEO_SETTLE, VIDEO_STEP = 0.5, 0.35, 0.45
LAND_WIDTH, LAND_SINK, STEP_CLEARANCE = 0.65, 0.25, 0.12
# Kicks taken from a video instead of the keyframes: per leg, the clip plant_clip.py wrote, cut from the stand
# before the kick (both feet down, the hips not yet turned) through the landing (clip_score.py finds those frames;
# a slow-motion replay goes through clip_speed.py first). A clip that starts in the chamber or stops at the
# re-chamber leaves the turn of the hips to the blend with the base, which asks for a quarter turn on one foot
# in 0.4 s. Both legs are resampled to one length, because a move has one duration.
VIDEO_KICKS = {"martelo": {"r": "data/martelo_r_ref_real.npz", "l": "data/martelo_l_ref_mirror.npz"}}


def from_video(path: str, frames: int, base: np.ndarray, kick: str, slow: float) -> tuple[np.ndarray, int, int]:
    """A planted video clip's poses resampled to `frames`, turned and moved so they begin where base is, and cut
    VIDEO_SETTLE s after its kicking foot lands, the first pose held longer where the foot needs the time to
    leave its corner and the last held where the clip ends first; and the frames between which that foot is off
    the floor."""
    clip = np.load(path)
    at = np.linspace(0, len(clip["qpos"]) - 1, frames)
    qpos = np.stack([np.interp(at, np.arange(len(clip["qpos"])), channel) for channel in clip["qpos"].T], axis=1)
    qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
    turn = yaw_of(base[3:7]) - yaw_of(qpos[0, 3:7])
    c, s = np.cos(turn), np.sin(turn)
    x, z = qpos[:, 0] - qpos[0, 0], qpos[:, 2] - qpos[0, 2]
    qpos[:, 0], qpos[:, 2] = base[0] + c * x + s * z, base[2] - s * x + c * z
    spin = np.array([np.cos(turn / 2), 0.0, np.sin(turn / 2), 0.0])
    qpos[:, 3:7] = [quat_mul(spin, q) for q in qpos[:, 3:7]]
    height = []
    for q in qpos:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        height.append(d.site_xpos[SOLE[kick]][:, 1].mean())
    up = np.flatnonzero(np.array(height) > OFF_FLOOR)
    ahead = lambda seconds: int(np.ceil(seconds * float(clip["fps"]) / slow))
    lifts, down = int(up[0]), int(up[-1]) + 1
    held = max(ahead(VIDEO_LEAVES) - lifts, 0)
    end = down + ahead(VIDEO_SETTLE)
    return qpos[[0] * held + [min(k, len(qpos) - 1) for k in range(end + 1)]], lifts + held, down + held
